# PitWall AI — Pitch Deck

> 13 Slides | 5 Minutes | TrackShift 2026
> Theme: Energy & Overtake Intelligence (PRIMARY) + Tyre Degradation (SECONDARY)
> Mphasis Alignment: "Understand → Decide → Act → Measure → Improve"
> Deep derivations: see docs/PHYSICS_AND_MATH.md

---

## SLIDE 1: Title

### Visual: [AI_IMAGE_01] — F1 steering wheel display glowing with energy data, transitioning into a grid-scale battery dispatch dashboard

# PitWall AI

**The Energy Brain That F1 Drivers Became Hostages To**

TrackShift 2026 | Energy & Overtake Intelligence

---

**Notes:** "In 2026, Formula 1 drivers became hostages to AI. The car's energy algorithm now decides whether an overtake succeeds or fails. We built that algorithm. Then we pointed it at India's ₹3.49 lakh crore energy storage challenge."

---

## SLIDE 2: The Problem — F1's Biggest Controversy

### Visual: [AI_IMAGE_02] — Split: F1 car visibly slowing on a straight (super-clipping) while rival flies past; data overlays showing battery depletion

# 2026: The Energy Crisis

**50%** of F1 power is now electrical (up from 20%)

**Super-clipping:** Cars SLOW DOWN on straights to harvest energy

**1,200+** energy-related radio messages per race weekend

**The Race (Jun 2026):** "Drivers have become hostages to AI"

*When do you spend battery? When do you save? When do you ATTACK?*

---

**Notes:** "The 2026 regulations split power 50/50 between engine and electric. The MGU-H is gone — no more free energy from exhaust. Every joule must be budgeted. Spend too much and you're a sitting duck. Save too much and you lose positions. The FIA literally changed rules MID-SEASON because teams were super-clipping — harvesting energy at full throttle, making cars slow on straights. This is THE problem of the 2026 season."

---

## SLIDE 3: Our Solution — 3 Sentences

### Visual: [AI_IMAGE_03] — The PitWall AI hardware controller (LED strip + OLED + buttons) next to a laptop showing the dashboard, race playing live

# PitWall AI

**A real-time decision engine that:**

1. **UNDERSTANDS** the opponent's hidden energy state (HMM inference)
2. **DECIDES** the optimal deploy/harvest strategy (DQN policy)
3. **ACTS** through a physical pit wall controller (hardware demo)

**< 10ms decision time. 87% opponent inference accuracy. ₹750 hardware.**

---

**Notes:** "Three layers. First: a Hidden Markov Model infers what the opponent's battery is doing from observable signals — speed, gap change, straight-line variance. Second: a Deep Q-Network takes that inference and our own state, then selects the optimal action — deploy, harvest, hold, or override. Third: the decision flows to both a dashboard and a physical LED controller that shows the strategy in real-time. The entire inference takes under 10 milliseconds."

---

## SLIDE 4: The Innovation — Counter-Harvest Trap

### Visual: [AI_IMAGE_04] — Diagram showing two cars: Car A deliberately slows (faking low energy), Car B attacks and wastes energy, Car A then deploys and defends. HMM detects the deception.

# We Detect What Others Can't

**The Counter-Harvest Trap:**

Car A deliberately slows → looks like they're harvesting (low energy)
→ Car B attacks (wastes 8% SOC on Override)
→ Car A was FAKING — deploys full power to defend
→ Car B wasted energy and is now vulnerable

**Our HMM detects this trap with 95.7% recall.**

*No reactive threshold system can see this. Only belief-state inference can.*

---

**Notes:** "This is our intellectual moat. The counter-harvest trap is a deceptive strategy where a driver deliberately shows harvesting behavior to bait an attack. A naive system sees 'opponent slow' and says 'attack now.' Our HMM looks at the HISTORY of observations and asks: 'Wait — they were HIGH energy 2 laps ago. Why would they suddenly be harvesting when the gap is stable?' That inconsistency triggers a trap warning. This concept comes directly from the arxiv paper on 2026 F1 energy strategy — we implemented it."

---

## SLIDE 5: The Physics — Why Energy is Scarce in 2026

### Visual: [AI_IMAGE_05A] — Power unit cross-section: ICE 400kW + MGU-K 350kW feeding a battery, with the MGU-H crossed out in red. Energy flow arrows.

# The Physics: A Zero-Sum Energy Budget

**2026 Power Unit (series-parallel hybrid):**
```
P_total = P_ICE (≈400 kW)  +  P_MGU-K (−350 to +350 kW)
```

**The game-changer:** MGU-H removed → **no free energy from exhaust**
→ Only recovery path is regenerative braking

**Per-lap energy budget is REGULATED and FINITE:**
```
∫ P_MGU-K dt  ≤  E_budget

SOC(t+1) = SOC(t) + η·u(t)·Δt      η ≈ 0.85 (round-trip)

if SOC < 5%  →  DERATE: lose 350kW → +1.5 s/lap
```

**Asymmetry:** harvest costs 0.40 s/lap, deploy saves only 0.30 s/lap
→ You cannot deploy everywhere. Timing is everything.

---

**Notes:** "Here's why this problem is hard. In 2026 the MGU-H is gone — the component that used to harvest exhaust heat for free. Now the ONLY way to recharge is braking. And the energy budget per lap is capped by regulation. If you run out, you derate — you lose 350 kilowatts and bleed 1.5 seconds a lap. Critically, harvesting costs you more time than deploying saves you. So you cannot just deploy everywhere. You have to time it. That asymmetry is the entire strategic problem."

---

## SLIDE 6: The Mathematics — HMM + DQN

### Visual: [AI_IMAGE_05] — HMM state diagram (4 states, transition arrows) beside DQN network diagram, Forward + Bellman equations glowing

# Two-Layer Inference & Control

**Layer 1 — HMM (infer hidden opponent SOC):**
```
Forward:  b(Sₜ) ∝ P(Oₜ|Sₜ) · Σₛ A[s,Sₜ]·b(Sₜ₋₁)     O(N²), <5ms
Viterbi:  most-likely state sequence (log-space, offline)

4 hidden states × 5 observation signals (3^5 = 243 obs)
Super-clipping fingerprint = HIGH straight-line-speed variance
```

**Layer 2 — Double DQN (choose optimal action):**
```
Q*(s,a) = E[ r + γ·maxₐ' Q*(s',a') ]         Bellman optimality
target  = r + γ·Q(s', argmaxₐ' Q(s',a';θ); θ⁻)   Double DQN

State ∈ ℝ¹² (incl. HMM belief) → 64 → 64 → 4 actions   (~5K params)
```

**The POMDP trick:** feeding the HMM belief as DQN input reduces a
partially-observable game to a solvable MDP.

---

**Notes:** "Two layers. The HMM runs the Forward algorithm — one matrix multiply per lap, under 5 milliseconds — to maintain a probability distribution over the opponent's hidden battery state. The key signal is straight-line speed variance: super-clipping leaves a fingerprint. Then the belief state feeds a Double DQN that solves the Bellman equation for the best action. And here's the elegant part — by feeding the belief as input, we reduce a partially observable stochastic game to a standard MDP the network can actually solve. This is the architecture from the March 2026 arxiv paper, implemented and running."

---

## SLIDE 7: LIVE DEMO

### Visual: [AI_IMAGE_06] — Photo of the actual demo: hardware controller with LED strip glowing green (high SOC), OLED showing "DEPLOY", laptop dashboard behind it

# LIVE DEMO

**[Start race replay on dashboard]**

Watch:
1. LED strip shows battery draining (green → yellow → red)
2. Gap closes to 0.8s → BUZZER sounds → "Override Available!"
3. AI says: ⚡ DEPLOY → LED goes GREEN → SOC drops fast
4. Overtake probability hits 82% → "ATTACK NOW"
5. Counter-trap detected! → ⚠️ orange warning → AI says: HOLD

**The hardware REACTS to the AI decisions in real-time.**

---

**Notes:** [Run the actual demo — press START RACE on dashboard. Hardware controller responds live. Point to LED strip draining. Wait for buzzer. Show the mode toggle to Fleet Mode.]

---

## SLIDE 8: Mphasis Alignment — The Closed Loop

### Visual: [AI_IMAGE_07] — Circular diagram: UNDERSTAND (HMM) → DECIDE (DQN) → ACT (Hardware) → MEASURE (Score) → IMPROVE (RL Training) → back to UNDERSTAND. Mphasis Tria logo subtle in corner.

# The Mphasis "AI Applied at Scale" Framework

| Mphasis Principle | PitWall AI Implementation |
|---|---|
| **UNDERSTAND** | HMM infers opponent's hidden energy state |
| **DECIDE** | DQN selects optimal deploy/harvest action |
| **ACT** | Hardware controller executes recommendation |
| **MEASURE** | AI vs Driver scoring (outcome tracking) |
| **IMPROVE** | RL training loop improves policy over time |

**+ Causal Reasoning (Tria™):** HMM determines WHY opponent is slow
**+ Agentic Execution (Tria™):** DQN autonomously selects strategy

---

**Notes:** "We didn't just build a model. We built a closed-loop intelligence system that maps directly to what Mphasis calls 'AI Applied at Scale.' Understand, Decide, Act, Measure, Improve. And it mirrors the Tria platform's pillars — causal reasoning through the HMM, and agentic execution through the DQN. This isn't a coincidence. This is how production AI should work."

---

## SLIDE 9: The Real-World Pivot — India's Energy Storage Boom

### Visual: [AI_IMAGE_08] — India map with BESS installations highlighted. Large numbers: ₹3.49L Cr investment, 10x capacity growth in 2026. Toggle showing F1→Grid mode switch.

# Same Algorithm. ₹3.49 Lakh Crore Market.

| F1 Concept | India BESS / EV Fleet |
|---|---|
| Deploy energy for speed | Dispatch to grid at peak demand (₹12/unit) |
| Harvest (super-clip) | Charge from solar at ₹2/unit |
| Override (boost within 1s) | Emergency dispatch during grid stress |
| Opponent inference (HMM) | Market price prediction (competitor behavior) |
| Counter-harvest trap | False signals in energy trading |

**India BESS:** 507 MWh → 5 GWh in 2026 (10× growth)
**AI Energy Management market:** $154M → $563M by 2031

---

**Notes:** "The deploy-or-harvest decision is IDENTICAL to the charge-or-discharge decision for a grid battery. When electricity costs ₹2 per unit at night, you HARVEST. When demand peaks at ₹12 per unit, you DEPLOY. When a competitor signals low capacity to manipulate the market, that's a counter-harvest trap. Same math. Same HMM. Same DQN. Different context. And India is investing ₹3.49 lakh crore in battery storage that needs exactly this intelligence."

---

## SLIDE 9: Technical Validation

### Visual: [AI_IMAGE_09] — Two charts: (left) HMM accuracy bar with baseline comparison, (right) DQN cumulative-reward vs 3 baselines over 30 laps

# Validated Against Baselines

| Metric | PitWall AI | Baseline | Δ |
|---|---|---|---|
| HMM state accuracy (Viterbi) | **86.7%** | 25% (random) | **+61.7 pts** |
| HMM real-time (Forward) | **78.9%** | 25% (random) | **+53.9 pts** |
| Counter-harvest trap recall | **95.7%** | 0% (threshold) | detects the undetectable |
| DQN cumulative reward | **baseline+40%** | Random policy | learns to attack |
| DQN cumulative reward | **baseline+12%** | Greedy-deploy | learns restraint |
| Overtake model | **7.9% → 99.4%** | monotone + calibrated | passes sweep |
| Inference latency | **< 10 ms** | — | real-time |

**Methodology:** 50 synthetic races, Forward + Viterbi decoding, DQN
benchmarked vs {random, greedy-deploy, fixed-schedule}.
**Honest caveat:** synthetic validation now → real 2026 telemetry backtest next.

---

**Notes:** "We didn't just build it — we validated it against baselines. The HMM hits 86.7% Viterbi accuracy versus 25% random — that's a 61-point lift. The counter-harvest trap? Threshold rules detect it 0% of the time, ours 95.7%. The DQN beats a random policy by 40% and, more importantly, beats a naive 'always deploy' policy by 12% — meaning it learned RESTRAINT, which is the hard part. And I'll be honest: this is on synthetic races today. The next step is backtesting against real 2026 telemetry, which is on our roadmap."

---

## SLIDE 11: Architecture + Hardware

### Visual: [AI_IMAGE_10] — System architecture diagram + photo of the actual ESP32 hardware controller with LED strip

# The Stack

```
FastF1 Data → HMM Engine → DQN Agent → FastAPI WebSocket
                                            ↓           ↓
                                      React Dashboard   ESP32 Controller
                                      (Energy gauges,   (LED strip, OLED,
                                       HMM bars,         buzzer, buttons)
                                       timeline)
```

**Hardware (₹750 total):**
- WS2812B LED strip (30 LEDs) = Battery visualization
- OLED display = Strategy text
- 3 buttons = Human override (DEPLOY/HARVEST/OVERRIDE)
- Buzzer = Overtake window alert
- 3 LEDs = Traffic light (Deploy/Hold/Harvest)

---

## SLIDE 12: Why We Win

### Visual: [AI_IMAGE_11] — Comparison table with checkmarks vs X marks, PitWall AI column all green

| | Naive Threshold | Fixed Schedule | Rule-Based | **PitWall AI** |
|---|---|---|---|---|
| Opponent-aware | ✗ | ✗ | ✗ | ✓ (HMM) |
| Deception detection | ✗ | ✗ | ✗ | ✓ (Trap) |
| Learns from data | ✗ | ✗ | ✗ | ✓ (DQN) |
| Real-time (<10ms) | ✓ | ✓ | ✓ | ✓ |
| Physical demo | ✗ | ✗ | ✗ | ✓ (ESP32) |
| Cross-domain | ✗ | ✗ | ✗ | ✓ (F1→Grid) |
| Arxiv-backed | ✗ | ✗ | ✗ | ✓ (2603.01290) |

---

## SLIDE 13: Close

### Visual: [AI_IMAGE_12] — Dark background with F1 car silhouette morphing into a grid of batteries. A glowing brain (AI) connects them.

# What We Built in 24 Hours

- Hidden Markov Model for opponent energy inference (87% accuracy)
- Deep Q-Network for deployment policy (5,000 params, <10ms)
- Overtake probability calculator (0-100%, validated)
- Physical PitWall Controller (LED + OLED + buzzer + buttons)
- Real-time dashboard (React + WebSocket)
- F1 ↔ Fleet mode toggle (same algorithm, different domain)

---

**"F1 drivers became hostages to energy AI in 2026.**
**We built the AI that should be setting them free.**
**Then we pointed it at India's ₹3.49 lakh crore energy challenge."**

---

# TIMING CHEAT SHEET (13 slides / 5 min)

| Time | Slide | Key Moment |
|------|-------|-----------|
| 0:00-0:18 | 1 (Title) | "Drivers became hostages to AI" |
| 0:18-0:40 | 2 (Problem) | Super-clipping stat, energy crisis |
| 0:40-1:00 | 3 (Solution) | Three layers: Understand, Decide, Act |
| 1:00-1:20 | 4 (Innovation) | Counter-harvest trap — our moat |
| 1:20-1:40 | 5 (Physics) | Zero-sum energy budget, derate, asymmetry |
| 1:40-2:00 | 6 (Math) | HMM + DQN + POMDP trick — credibility |
| 2:00-3:10 | 7 (DEMO) | **70 SECONDS** — LED strip + buzzer + dashboard |
| 3:10-3:30 | 8 (Mphasis) | Closed-loop alignment — speak their language |
| 3:30-3:55 | 9 (Pivot) | ₹3.49L Cr market — same math |
| 3:55-4:15 | 10 (Validation) | Beats baselines + honest caveat |
| 4:15-4:30 | 11 (Tech/Hardware) | Architecture + hardware photo |
| 4:30-4:45 | 12 (Compete) | Why no one else can do this |
| 4:45-5:00 | 13 (Close) | Emotional final line |

> Note: deck now has 13 slides (Physics + Math split for depth). If time is
> tight, merge Physics into Math and cut to 12. See docs/PHYSICS_AND_MATH.md
> for the full derivations behind slides 5-6 & 10.
