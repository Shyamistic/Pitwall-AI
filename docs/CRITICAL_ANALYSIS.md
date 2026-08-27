# Critical Analysis: All 3 TrackShift 2026 Problem Statements

## The Honest Teardown

---

## Problem 1: Energy & Overtake Intelligence

### What They're Asking
Build a real-time decision engine that recommends optimal energy deployment modes and evaluates the risk-reward ratio of overtake windows.

### Why This Is Actually The Best Problem Statement

**Scientific Depth:**
- The 2026 F1 regulations introduce a 50/50 ICE/battery power split with driver-controlled "Override Mode" (MOM) — this is a BRAND NEW problem (regulations took effect March 2026)
- An actual academic paper exists: "HMM-POMDP Framework for 2026 F1 Energy Strategy" (arxiv, March 2026) — a Hidden Markov Model + Deep Q-Network approach achieving 92.3% inference accuracy
- Game theory (Stackelberg games) applied to racing energy management (arxiv 2024, 2026)
- Reinforcement Learning for multi-agent race strategies (multiple 2025-2026 papers)
- The "counter-harvest trap" — a deceptive strategy concept that's genuinely novel

**Real-World Relevance:**
- Direct mapping to EV fleet energy management (same optimization problem)
- Applicable to drone swarm energy coordination
- Maps to grid-scale battery storage dispatch (when to deploy stored energy)
- India's EV transition (Zypp, BluSmart) faces EXACTLY this: "when do I spend battery for speed vs conserve for range?"

**Demo Potential:**
- Real-time decision dashboard with live game state
- Hardware: ESP32 + LED bar showing battery state + physical "deploy" button
- F1 race replay with AI recommending deploy/harvest in real-time
- Split-screen: AI vs human decision comparison with outcome scoring
- Physical racing simulation (toy car track with energy management)

**Innovation Score: 9/10**
- Extremely timely (2026 regulations are CURRENT news)
- Game theory + RL + real-time optimization = deep tech
- HMM for opponent inference = novel and defensible

**Visual Demo Score: 7/10**
- Energy gauges, deployment maps, overtake probability — all visually rich
- BUT less immediately visceral than video CV (no bounding boxes on live video)
- Needs creative visualization to match CV's "wow" factor

**Hardware Score: 8/10**
- ESP32 as "pit wall" controller with LED energy bar, OLED display, buttons
- Physical servo/motor that speeds up when "deploy" is activated
- Could build a small track with motorized car that responds to AI decisions

---

## Problem 2: Track Limits Detection

### What They're Asking
Develop an AI-powered video analysis system to detect track-limit violations using CV and telemetry.

### Honest Assessment

**Scientific Depth:**
- Computer vision (YOLO + homography) — well-established, not novel
- FIA's ECAT system already exists and is deployed (we'd be replicating, not innovating)
- The academic paper on this (SciTePress 2026) uses basic YOLO — nothing groundbreaking
- Sub-pixel edge detection is the only "deep" math, and it's been solved since the 1990s

**Demo Potential:**
- Live video with colored overlays = MAXIMUM visual impact
- Judges see it working immediately — no explanation needed
- Hardware: camera + physical track mat = tangible demo

**Innovation Score: 5/10**
- We'd be building a simplified version of something that already exists (ECAT)
- The Mohali traffic pivot is compelling but the CORE TECH isn't novel
- Lane detection has been solved since Udacity's SDC nanodegree (2016)

**Visual Demo Score: 10/10**
- Hands down the most visually impressive
- Live video with real-time colored boundary overlays
- Bird's-eye view transformation is visually striking
- Mode toggle between F1/Traffic is a mic-drop moment

**Hardware Score: 7/10**
- ESP32-CAM streaming is proven and works
- But it's just a camera — no sensing novelty

**THE PROBLEM:** Judges from Haas F1 and Mphasis know that track limits CV is solved. They'll ask "how is this different from ECAT?" and "what's novel?" — and the answer is "it's cheaper" which isn't innovative enough.

---

## Problem 3: Tyre Degradation Intelligence

### What They're Asking
Create a predictive model that strips out noise from practice sessions to generate clean tyre degradation curves.

### Honest Assessment

**Scientific Depth:**
- PINN for battery/tyre health — validated in Nature Communications
- XGBoost regression with physics constraints — strong ML engineering
- Archard's Wear Law integration — proper physics
- Our trained model already achieves R²=0.9945 with road quality features

**Demo Potential:**
- Charts going down over time — not viscerally exciting
- No live action — it's predictions about the future
- Can show "what-if" scenarios with sliders — moderately interactive

**Innovation Score: 7/10**
- Physics-informed ML is genuinely advanced
- Road-quality-aware prediction is novel (no existing product does it)
- But hard to demonstrate the innovation visually

**Visual Demo Score: 4/10**
- The weakest visually — it's charts and numbers
- Requires explanation: "see how this curve diverges from that one"
- No live "aha!" moment

**Hardware Score: 6/10**
- Vibration sensor on tyre — conceptually interesting but hard to demo meaningfully
- The signal requires actual tire rotation which is impractical in a hackathon

---

## THE VERDICT: Optimal Strategy

### The Winning Architecture: Energy & Overtake Intelligence as PRIMARY

**Reasoning:**
1. **Most timely:** 2026 F1 regulations are CURRENT (drivers are "hostages to AI" right now)
2. **Deepest tech:** Game theory + HMM + RL + real-time optimization > simple CV or regression
3. **Most novel:** Counter-harvest trap detection, opponent state inference — genuinely new problems
4. **Best real-world impact:** EV energy management, grid storage dispatch, drone coordination
5. **Judges will respect it:** Haas F1 engineers live this problem EVERY RACE WEEKEND right now

**But we ENHANCE the visual demo by:**
- Incorporating Track Limits CV as the "overtake window detection" layer (video shows gap closing)
- Using the Tyre Degradation model as a constraint input (degraded tyres = can't attack)
- Building a PHYSICAL hardware demo that makes it tangible

### The Unified Architecture: "PitWall AI"

**One system. Three themes. One demo.**

```
┌─────────────────────────────────────────────────────────────────┐
│                        PITWALL AI                                 │
│   "Real-Time F1 Strategy Intelligence — Energy × Tactics × Wear"│
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  THEME 1 (PRIMARY): Energy & Overtake Decision Engine            │
│  • HMM for opponent state inference (battery level, mode)        │
│  • DQN/RL agent recommending: DEPLOY / HARVEST / HOLD            │
│  • Overtake probability calculation (gap + energy + tyre)        │
│  • Real-time "Override Mode" strategy recommendations            │
│                                                                   │
│  THEME 2 (VISUAL): Track Limits as Overtake Zone Detection       │
│  • CV detects when car is approaching overtake zone              │
│  • DRS/Override zones mapped on track                            │
│  • "Overtake window" visualization on live video/map             │
│                                                                   │
│  THEME 3 (CONSTRAINT): Tyre Degradation as Decision Input        │
│  • Tyre state feeds into overtake risk calculation               │
│  • "Can we attack?" depends on tyre grip remaining               │
│  • Degradation curves influence energy conservation strategy      │
│                                                                   │
├─────────────────────────────────────────────────────────────────┤
│  HARDWARE: ESP32 "Pit Wall Controller"                            │
│  • WS2812B LED strip = battery state visualization (real-time)   │
│  • OLED = strategy recommendation ("DEPLOY NOW!", "HOLD")         │
│  • Button = manual override trigger                              │
│  • Buzzer = alert for overtake window opening                    │
│  • Physical = race light tower (green=go, red=hold)              │
│                                                                   │
│  SOFTWARE: React Dashboard + FastAPI + RL Model                   │
│  • Live race replay (FastF1 data streaming at 1x speed)          │
│  • AI recommendations vs actual driver decisions                  │
│  • Outcome scoring: "AI would have gained 0.8s"                  │
│  • Overtake probability gauge (0-100%)                           │
│  • Energy state-of-charge with deployment map                    │
│  • F1 → EV Fleet translation panel                              │
└─────────────────────────────────────────────────────────────────┘
```

### Why This Wins

1. **Covers ALL THREE themes** → maximum rubric coverage
2. **Energy is the star** → deepest tech, most current, most novel
3. **Track Limits provides the visual layer** → overtake zones on video/map
4. **Tyre Deg provides the physics layer** → proven model (R²=0.99) as constraint
5. **Hardware is tangible and creative** → LED strip + buttons + buzzer = physical pit wall
6. **The demo is ALIVE** → replay a real race, AI making decisions in real-time, outcomes scored
7. **The commercial pivot is massive** → EV fleet energy dispatch, grid storage, drones

### The Key Insight for Judges

> "In 2026, F1 drivers became hostages to AI. The car's energy deployment algorithm determines whether an overtake succeeds or fails. We built the AI that should be making those decisions — one that doesn't just optimize energy, but infers what the OPPONENT is doing (HMM), predicts WHETHER to attack (RL), and factors in tyre grip remaining (physics model). Then we translated it to EV fleet energy management."

---

## Research Sources That Validate This Approach

| Source | What It Provides | Link |
|--------|-----------------|------|
| HMM-POMDP F1 Energy Strategy | Core architecture (HMM + DQN) | [arxiv 2603.01290](https://arxiv.org/abs/2603.01290) |
| Game-theoretic Energy Management F1 | Stackelberg game formulation | [arxiv 2405.11032](https://arxiv.org/abs/2405.11032) |
| Learning-based Multi-agent Race Strategies | RL for energy + tyre + pit | [arxiv 2602.23056](https://arxiv.org/abs/2602.23056) |
| F1 2026 Regs (50/50 split, Override Mode) | Problem definition | [formula1.com](https://www.formula1.com/en/latest/article/the-beginners-guide-to-the-2026-regulations.6j0tS0hrHG2T01tpmK6XYz) |
| "Hack the Track" Toyota hackathon winners | Team Krishna: overtake probability dashboard | [devpost.com](https://devpost.com/software/team-krishna) |
| F1-StratLab (multi-agent) | Open-source race strategy platform | [github.com/VforVitorio](https://github.com/VforVitorio/F1-StratLab) |
| PitStrat AI | Full-stack F1 strategy app (72 races) | [github.com/aryan211103](https://github.com/aryan211103/pitstrat-ai) |
| The Race: "Drivers hostages to AI in 2026" | Current relevance proof | [the-race.com](https://www.the-race.com/formula-1/how-f1-drivers-have-become-hostages-to-ai-in-2026/) |

---

## Hardware Budget for PitWall AI (₹3-4K)

| Component | Cost (INR) | Purpose |
|-----------|-----------|---------|
| ESP32 DevKit (owned) | ₹0 | Main controller |
| WS2812B LED strip (30 LEDs) | ₹250-400 | Battery state visualization |
| OLED 0.96" (owned) | ₹0 | Strategy text display |
| Push buttons (3x) | ₹30 | DEPLOY / HARVEST / OVERRIDE triggers |
| Active buzzer | ₹20 | Overtake window alert |
| LED tower (3x large LEDs: red/yellow/green) | ₹30 | Traffic light strategy indicator |
| Small speaker/piezo | ₹50 | Audio feedback |
| 3D-printed/cardboard enclosure | ₹200 | "Pit Wall Console" housing |
| Jumper wires, resistors, breadboard | ₹150 | Connections |
| **TOTAL** | **~₹750-900** | Well within budget |

**The physical "Pit Wall Controller" is the demo star:**
- LED strip shows battery depleting/charging in real-time (synced to race replay)
- Green/Yellow/Red tower lights up based on "DEPLOY/HOLD/HARVEST" recommendation
- Buzzer sounds when overtake window opens
- Button press triggers "Override Mode" — LED strip flashes, strategy changes
- OLED shows "ATTACK! 78% probability" or "HOLD: Tyre deg too high"

This is FAR more impressive hardware than "a camera pointed at a mat."

---

## Final Recommendation

**Go with Energy & Overtake Intelligence as PRIMARY.** Incorporate all three themes into one unified "PitWall AI" system. The hardware demo (LED strip + buttons + buzzer + OLED) creates a physical, interactive experience that Track Limits CV can't match for innovation, and the RL/HMM tech depth gives you an unassailable position in the "Innovation & Creativity" and "Tech Execution" criteria.

The key visual moments:
1. LED strip draining/filling in sync with the race replay (PHYSICAL wow)
2. Green light → "DEPLOY NOW" → buzzer sounds → on-screen overtake succeeds (AUDIO wow)
3. AI vs Human comparison: "The AI recommended deploy at Turn 4. The driver waited until Turn 7. Lost 0.3 seconds." (INTELLECTUAL wow)
4. "Same algorithm on an EV fleet": toggle to show energy dispatch optimization for delivery vehicles (COMMERCIAL wow)

---

## DEEP RESEARCH ADDENDUM (Aug 26, 2026)

### A. The 2026 F1 Energy Revolution — Why This is THE Problem to Solve

The 2026 F1 season has fundamentally changed racing through energy management:

**Key 2026 Regulation Changes:**
- 50/50 power split: ICE provides ~400kW, MGU-K provides ~350kW
- MGU-H REMOVED — no more free exhaust energy harvesting
- Driver-controlled "Override Mode" (MOM): 350kW boost when within 1 second of car ahead (replaces DRS)
- "Boost Button": deploys extra energy at driver's discretion
- "Super-clipping": cars HARVEST energy while at full throttle (slowing down!) — the season's biggest controversy
- Energy budget per lap is FIXED — spend too much early, you're a "sitting duck" later

**Why this matters RIGHT NOW (August 2026):**
- The Race (Jun 2026): "F1 drivers have become hostages to AI" — article explicitly says results are decided by energy algorithms
- FIA changed energy rules DURING THE SEASON (reduced qualifying harvest from 9MJ to 8MJ before Japanese GP)
- Teams are "scrambling to exploit" super-clipping strategies
- Every single article about the 2026 season mentions energy management as THE defining challenge

**The TrackShift judges (Haas F1 engineers) live this problem EVERY DAY.** Building a solution for it shows you understand their world.

### B. Published Academic Foundations (2024-2026)

| Paper | Architecture | Key Finding |
|-------|-------------|-------------|
| HMM-POMDP for F1 2026 (arxiv 2603.01290) | 40-state HMM + DQN | 92.3% ERS inference accuracy; detects "counter-harvest trap" |
| Game-theoretic Energy Management F1 (arxiv 2405.11032) | Stackelberg game + bilevel optimization | Interaction-aware energy strategy with drag model |
| Learning-based Multi-agent Race Strategies (arxiv 2602.23056) | Multi-agent RL | Balances energy + tyres + aero + pit decisions jointly |
| Competitor-aware Electric Endurance Racing (arxiv 2603.28286) | RL for battery + pit scheduling | Two-agent, 45-lap simulated race environment |
| Towards Learning-Based F1 Strategies (arxiv 2512.21570) | Lap-time maps + dynamic tyre model + RL | Fast inference suited for real-time human decision support |

### C. Open-Source Implementations Available

| Repo | What It Gives Us |
|------|-----------------|
| [F1-StratLab](https://github.com/VforVitorio/F1-StratLab) | Multi-agent AI platform for F1 race replay + strategy simulation |
| [PitStrat AI](https://github.com/aryan211103/pitstrat-ai) | Full-stack F1 strategy app with 72 races of historical data |
| [pit-stop-simulator](https://github.com/rembertdesigns/pit-stop-simulator) | RL (PPO, Q-learning) + Streamlit for interactive strategy |
| [DRL-Energy-Management](https://github.com/lryz0612/DRL-Energy-Management) | Deep RL for hybrid vehicle energy management |
| [battery-optimisation-with-drl](https://github.com/RichardFindlay/battery-optimisation-with-drl) | DQN for grid-scale battery dispatch |
| [open-pit-wall](https://github.com/IAmTomShaw/open-pit-wall) | WebSocket broadcast of real F1 timing data (simulated live) |
| [MarkovGameSolvers](https://github.com/sailik1991/MarkovGameSolvers) | Nash/Stackelberg equilibrium for Markov Games |
| [mchmm](https://github.com/maximtrp/mchmm) | HMM + Viterbi in Python (NumPy/SciPy) |
| [OpenF1 API](https://openf1.org/docs) | Free real-time + historical F1 telemetry (all 18 endpoints) |
| [LEDPowerPercentage](https://github.com/gizmocuz/LEDPowerPercentage) | ESP32 + WS2812B LED strip showing battery % via MQTT |

### D. The "Super-Clipping" Angle — Our Unique Hook

**Super-clipping is F1 2026's biggest controversy.** It's when the MGU-K harvests energy WHILE the driver is at full throttle — effectively slowing the car down to charge the battery for later deployment.

Our system can:
1. **Detect when super-clipping is optimal** (sacrifice 5km/h now to gain 0.3s deployment later)
2. **Visualize the trade-off in real-time** (LED strip shows: "harvesting here → deploying THERE")
3. **Compare strategies**: team A super-clips at Turn 3, team B doesn't → who wins?

This is THE talking point of the season. Addressing it directly shows extreme domain expertise.

### E. Real-World Commercial Translation

**F1 Problem → India's Energy Problem (1:1 mapping):**

| F1 Concept | India Grid/EV Equivalent | Market Size |
|---|---|---|
| Battery energy budget per lap | BESS dispatch per day (charge/discharge cycles) | ₹3.49 lakh crore investment needed |
| Override Mode (boost when close) | Peak demand response (dispatch stored energy when grid stressed) | India AI-in-Energy: $1.5B by 2033 |
| Super-clipping (harvest at cost of speed) | Curtailment management (store excess solar/wind for later dispatch) | India Smart Grid: $24B by 2034 |
| Opponent state inference (HMM) | Market price prediction for energy trading | BESS capacity surging 10x in 2026 |
| Deploy/Harvest optimization | EV fleet: when to charge (cheap rates) vs when to drive (earn revenue) | Zypp FleetEase.ai just launched |

**India's BESS Market Stats (2026):**
- Operational capacity jumping from 507 MWh → 5 GWh (10x growth THIS YEAR)
- Government VGF scheme: ₹9,400 crore
- PLI scheme for battery manufacturing: ₹18,100 crore
- Total investment pipeline: ₹3.49 lakh crore
- India AI-powered Energy Management Software market: $154M (2025) → $563M (2031) [24.4% CAGR]

### F. Hardware "PitWall Controller" — Physical Demo Supremacy

**MIT "HARD MODE" (2026) insight:** "AI is shifting hackathons from software to hardware." Over 200 participants in MIT's Hardware × AI hackathon built tangible AI-powered systems.

**Our hardware demo:**
```
┌──────────────────────────────────────────────┐
│          PITWALL CONTROLLER (ESP32)           │
│                                              │
│  ┌──────────────────────────────────────┐    │
│  │  WS2812B LED Strip (30 LEDs)        │    │
│  │  ████████████████░░░░░░░░░░░░        │    │
│  │  ← BATTERY STATE (live animated) →   │    │
│  └──────────────────────────────────────┘    │
│                                              │
│  ┌──────┐  ┌──────┐  ┌──────┐              │
│  │ 🟢  │  │ 🟡  │  │ 🔴  │  Traffic     │
│  │DEPLOY│  │ HOLD │  │HARVEST│  Light      │
│  └──────┘  └──────┘  └──────┘              │
│                                              │
│  ┌─────────────────────┐                    │
│  │  OLED DISPLAY       │                    │
│  │  "ATTACK! 78%"      │                    │
│  │  "Gap: 0.7s"        │                    │
│  │  "SOC: 62%"         │                    │
│  └─────────────────────┘                    │
│                                              │
│  [DEPLOY] [OVERRIDE] [HARVEST] ← Buttons    │
│                                              │
│  🔊 Buzzer (beeps on overtake window)        │
│                                              │
└──────────────────────────────────────────────┘
```

**Budget:** ~₹750-900 total (LED strip ₹300, buttons ₹30, buzzer ₹20, all else owned)

**Demo interaction:**
- Replay a real 2026 race lap-by-lap
- LED strip animates battery depleting/charging in REAL-TIME
- When gap < 1 second: buzzer beeps, green LED lights, OLED shows "ATTACK!"
- Press DEPLOY button → LED strip drains fast, dashboard shows speed increase
- Press HARVEST button → LED strip fills, car slows (super-clipping visualization)
- AI agent competes against human button-pressing → shows who manages energy better

### G. The Toyota "Hack the Track" Precedent

Toyota's motorsport hackathon (2025) was won by "Team Krishna" who built:
- Live Overtake Probability (78% chance to pass RIGHT NOW)
- Ghost Mode (overlay current lap vs fastest)
- Sector analysis with G-force traces

**Key insight:** They won with a SIMPLER version of what we're proposing. Our HMM + DQN + hardware controller is a significant step beyond. And TrackShift is specifically asking for the energy dimension that Team Krishna didn't address.

### H. Final Architecture Decision: CONFIRMED

**PitWall AI** — Energy & Overtake Intelligence Engine with:
1. **HMM Layer** → Infer opponent battery state from telemetry signals
2. **DQN Policy** → Recommend DEPLOY / HARVEST / HOLD / OVERRIDE
3. **Overtake Probability** → Real-time % based on gap + energy + tyre state
4. **Hardware Controller** → ESP32 + LED strip + OLED + buttons + buzzer
5. **Dashboard** → Live race replay with AI recommendations and outcome scoring
6. **Commercial Pivot** → Same algorithm for BESS grid dispatch / EV fleet energy management

**All three themes satisfied:**
- Theme 1 (Energy & Overtake): PRIMARY — the entire system
- Theme 2 (Track Limits): Overtake zones detection + DRS/MOM zone mapping
- Theme 3 (Tyre Degradation): Tyre state as input constraint (our R²=0.99 model feeds "can we attack?")

**This is the strategy. Let's build it.**


---

## I. MPHASIS ALIGNMENT — Why PitWall AI Mirrors Their Product Philosophy

### Mphasis Key Findings:

**Their Tagline:** "AI without Intelligence is Artificial" — they want CONTEXTUAL AI that reasons, not just pattern-matches.

**Their Framework (AI Applied at Scale):** "Understand → Decide → Act → Measure → Improve" — a closed-loop system.

**Their Latest Product (Mphasis Tria™, launched June 2026):** An enterprise agency platform connecting:
1. Enterprise Knowledge (know what's happening)
2. Causal Reasoning (know WHY it's happening)
3. Agentic Execution (take autonomous action)

**Their Haas F1 Partnership Focus:**
- Real-time data analysis
- Predictive modeling
- Performance optimization
- "Scalable digital foundations suited to a high-performance, always-on sporting environment"

**Their TrackShift Mandate (from Mphasis press release):**
> "Solutions that could leap across sectors — racing to agriculture, logistics, manufacturing — without being chained to one use case."

### How PitWall AI PERFECTLY Mirrors Mphasis's Philosophy:

| Mphasis Principle | PitWall AI Implementation |
|---|---|
| "Understand" | HMM infers opponent battery state from observable signals |
| "Decide" | DQN policy selects DEPLOY / HARVEST / HOLD / OVERRIDE |
| "Act" | Real-time recommendation to driver/operator (LED + dashboard) |
| "Measure" | Outcome scoring: AI vs human decision comparison per lap |
| "Improve" | RL agent improves policy with each race/simulation |
| "Causal Reasoning" (Tria) | HMM determines WHY opponent is slow (harvesting? degraded? tactical trap?) |
| "Agentic Execution" (Tria) | Autonomous DQN agent makes strategy calls without human intervention |
| "AI without Intelligence is Artificial" | Our system doesn't just predict — it REASONS about opponent intentions |
| "Leap across sectors" | F1 → EV fleet dispatch → BESS grid storage → drone swarm energy |
| "Real-time, always-on" | <200ms decision latency, continuous inference during race |

### The Pitch Angle to Mphasis Judges:

> "We didn't just build an AI model. We built a closed-loop intelligence system that UNDERSTANDS the environment (HMM inference), DECIDES the optimal action (DQN policy), ACTS through a physical interface (hardware controller), MEASURES outcomes (AI vs human scoring), and IMPROVES over time (RL training loop). This is exactly what Mphasis calls 'AI Applied at Scale' — and exactly what the Tria platform enables for enterprises."

### Why This Will Resonate:

1. Mphasis invested ₹260 Cr in AI platforms (Tria). Our project validates their thesis using their framework.
2. Mphasis's Haas F1 work focuses on "real-time data analysis and predictive modeling" — that's literally our system.
3. The "leap across sectors" requirement is satisfied more convincingly by energy optimization (F1 → grid → EV → drones) than by CV or tyre prediction.
4. The Mphasis Foundation wants to "support creation of 200 startups" — our commercial pivot (BESS dispatch AI) is a ₹500Cr+ market opportunity.
5. Mentioning Tria's "causal reasoning + agentic execution" framework in our pitch shows we've done homework on the judges' company.
