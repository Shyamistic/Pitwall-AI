# PitWall AI — Requirements Specification

## Project Overview

**PitWall AI** is a real-time energy deployment decision engine that uses Hidden Markov Models (HMM) for opponent state inference and Deep Q-Networks (DQN) for optimal energy strategy — translating F1 2026's revolutionary energy management challenge into commercial energy dispatch optimization.

**TrackShift 2026 Themes Covered:**
- Energy & Overtake Intelligence (PRIMARY — full implementation)
- Tyre Degradation Intelligence (SECONDARY — feeds as constraint input)
- Track Limits Detection (TERTIARY — overtake zone detection layer)

**Target Hackathon:** TrackShift Innovation Challenge 2026, Plaksha University, Sep 12-13

**Mphasis Alignment:** Implements their "Understand → Decide → Act → Measure → Improve" closed-loop framework and mirrors Mphasis Tria™'s causal reasoning + agentic execution architecture.

---

## Functional Requirements

### FR-1: Opponent State Inference via HMM (Core Intelligence)

**User Story:** As a race engineer, I want the system to infer the opponent's hidden battery state (State of Charge, deployment mode, and Override Mode status) from publicly observable telemetry signals, so I can anticipate their strategy.

**Acceptance Criteria:**
- [ ] AC-1.1: HMM models 4 ERS states: HIGH (80-100%), MEDIUM (40-80%), LOW_HARVEST (0-40%, charging), LOW_DERATE (0-40%, power-limited)
- [ ] AC-1.2: Observes 5 telemetry signals: speed delta, sector time delta, throttle application pattern, gap change rate, straight-line speed variation
- [ ] AC-1.3: Uses Viterbi algorithm for most-likely state sequence decoding
- [ ] AC-1.4: Uses Forward algorithm for real-time probability distribution over states
- [ ] AC-1.5: Achieves >85% inference accuracy on synthetic race data
- [ ] AC-1.6: Detects "counter-harvest trap" (opponent faking low energy to bait an attack) with >80% recall
- [ ] AC-1.7: Updates belief state every lap (or on significant telemetry change)
- [ ] AC-1.8: Outputs probability distribution: P(HIGH), P(MEDIUM), P(LOW_H), P(LOW_D)

### FR-2: Energy Deployment Policy via DQN (Decision Engine)

**User Story:** As a race engineer, I want the AI to recommend the optimal energy deployment action (DEPLOY / HARVEST / HOLD / OVERRIDE) based on the current race state and inferred opponent state, so I can maximize race performance.

**Acceptance Criteria:**
- [ ] AC-2.1: DQN takes state vector: [own_SOC, opponent_belief_state(4), gap_to_car_ahead, gap_to_car_behind, lap_number, tyre_degradation, track_sector]
- [ ] AC-2.2: Outputs 4 discrete actions: DEPLOY (max power), HARVEST (charge battery), HOLD (balanced), OVERRIDE (boost mode within 1 sec)
- [ ] AC-2.3: Reward function balances: lap time gain (+), energy conservation (+), overtake success (+), failed attack penalty (-)
- [ ] AC-2.4: Respects energy budget constraint (cannot deploy more than available SOC)
- [ ] AC-2.5: Respects Override Mode rules (only available when gap < 1 second)
- [ ] AC-2.6: Pre-trained on simulated races; real-time inference < 10ms
- [ ] AC-2.7: Outperforms naive "always deploy" and "fixed schedule" baselines by >5% in race outcome

### FR-3: Overtake Probability Calculator

**User Story:** As a race engineer, I want a real-time probability estimate of overtake success, so I can decide whether to commit energy to an attack.

**Acceptance Criteria:**
- [ ] AC-3.1: Inputs: gap (s), own SOC (%), opponent inferred SOC (%), tyre delta (laps), track section (straight/corner)
- [ ] AC-3.2: Outputs: overtake probability (0-100%) with confidence band
- [ ] AC-3.3: Updates every 500ms during race replay
- [ ] AC-3.4: Considers "super-clipping" risk: if opponent is harvesting, they'll be slow NOW but fast LATER
- [ ] AC-3.5: Visual gauge on dashboard + hardware controller

### FR-4: Real-Time Race Simulation & Replay

**User Story:** As a demo viewer, I want to see the AI making energy decisions in real-time during a race replay, so I can understand how it works and compare its decisions against the actual driver.

**Acceptance Criteria:**
- [ ] AC-4.1: Replays real F1 2024 race data (FastF1) at configurable speed (1x, 2x, 5x)
- [ ] AC-4.2: Shows lap-by-lap progression with energy state, gap, and tyre info
- [ ] AC-4.3: AI recommendations appear in real-time as race unfolds
- [ ] AC-4.4: "AI vs Driver" scoring: counts how many decisions the AI got right vs the driver's actual choices
- [ ] AC-4.5: Supports simulated 2026-rules mode with Override Mode mechanics
- [ ] AC-4.6: Streams data to hardware controller via WebSocket/Serial

### FR-5: Hardware PitWall Controller (ESP32)

**User Story:** As a hackathon judge, I want to see a physical device that responds to the AI decisions in real-time — showing battery state, recommendations, and alerts through LEDs, display, and sound — so I experience the system tangibly.

**Acceptance Criteria:**
- [ ] AC-5.1: WS2812B LED strip (30 LEDs) shows battery SOC in real-time (green→yellow→red gradient, animated depletion/charging)
- [ ] AC-5.2: 3-LED "traffic light" shows current recommendation: GREEN=DEPLOY, YELLOW=HOLD, RED=HARVEST
- [ ] AC-5.3: OLED displays: current action, overtake probability %, gap to opponent, SOC %
- [ ] AC-5.4: Buzzer sounds when overtake window opens (gap < 1 second)
- [ ] AC-5.5: Physical buttons allow manual DEPLOY/HARVEST/OVERRIDE input (human vs AI comparison)
- [ ] AC-5.6: Syncs with dashboard via WiFi (WebSocket) with < 500ms latency
- [ ] AC-5.7: Self-contained portable unit with USB power

### FR-6: Interactive Dashboard

**User Story:** As a demo viewer, I want a visually rich real-time dashboard showing the AI's reasoning, race state, energy flow, and outcome comparison on screen.

**Acceptance Criteria:**
- [ ] AC-6.1: Energy State Panel: animated battery gauge with deploy/harvest flow arrows
- [ ] AC-6.2: Overtake Probability Gauge: 0-100% radial gauge with color gradient
- [ ] AC-6.3: Race Position Panel: minimap showing car positions and gaps
- [ ] AC-6.4: AI Recommendation Feed: scrolling list of "DEPLOY at T4", "HOLD: opponent harvesting", etc.
- [ ] AC-6.5: HMM Belief State Panel: bar chart showing P(opponent in each state)
- [ ] AC-6.6: AI vs Driver Score: running tally of correct/incorrect decisions
- [ ] AC-6.7: Mode Toggle: "F1 Race Mode" ↔ "EV Fleet Mode" (same algorithm, different context)
- [ ] AC-6.8: Dark theme, F1-inspired, real-time animations, WebSocket-driven updates

### FR-7: Commercial Pivot — EV Fleet / Grid Storage Mode

**User Story:** As a judge evaluating real-world impact, I want to see the same algorithm applied to commercial energy dispatch (EV fleet charging or grid battery storage), proving the F1-to-real-world translation.

**Acceptance Criteria:**
- [ ] AC-7.1: "Fleet Mode" toggle shows: vehicles as "cars", grid demand as "opponent", SOC as battery level, deploy/harvest as charge/discharge
- [ ] AC-7.2: Maps F1 concepts: Override Mode → peak demand response, Super-clipping → curtailment management, Opponent inference → market price prediction
- [ ] AC-7.3: Shows clear ₹ savings from AI-optimized dispatch vs naive scheduling
- [ ] AC-7.4: References India's BESS market ($24B by 2034) in the UI

---

## Non-Functional Requirements

### NFR-1: Performance
- HMM inference: < 5ms per state update
- DQN inference: < 10ms per action selection
- Dashboard update rate: ≤ 500ms
- Hardware LED animation: 30 FPS (smooth transitions)
- Race replay at 1x speed: one decision per simulated lap (~90s real-time)

### NFR-2: Demo-ability
- Full system runs on single laptop + ESP32 hardware controller
- No internet required during demo (pre-cached race data + pre-trained models)
- Setup time < 3 minutes
- Hardware controller is portable and visually impressive from 3 meters

### NFR-3: Scientific Rigor
- HMM transition/emission matrices documented with physical justification
- DQN reward function explicitly stated and tuned
- Comparison against baselines (random, greedy, fixed-schedule)
- References to arxiv papers in presentation

### NFR-4: Technology Constraints
- Python 3.11+ for backend/ML
- NumPy/SciPy for HMM implementation
- PyTorch for DQN (lightweight, < 100K parameters)
- FastAPI + WebSocket for real-time streaming
- React + Plotly for dashboard
- Arduino/C++ for ESP32 firmware
- FastF1 for race data
- Budget: Hardware < ₹1,000; Cloud < $100

---

## Evaluation Alignment

| Criterion (Weight) | How PitWall AI Satisfies It |
|---|---|
| Tech Execution (25%) | Working HMM + DQN + hardware controller + dashboard, all integrated live |
| Innovation (25%) | Counter-harvest trap detection, opponent inference via HMM — genuinely novel (arxiv-level) |
| Understanding the Problem (20%) | Deep knowledge of 2026 regs (Override Mode, super-clipping, 50/50 split) |
| Scalability & Impact (20%) | Direct translation to India's $24B smart grid / ₹3.49L Cr BESS market |
| Presentation (10%) | Physical hardware wow + live race replay + AI vs Human scoring |

## Mphasis Tria™ Alignment

| Tria Pillar | PitWall AI Component |
|---|---|
| Enterprise Knowledge | Race telemetry + F1 regulation rules encoded |
| Causal Reasoning | HMM infers WHY opponent behaves a certain way |
| Agentic Execution | DQN autonomously selects optimal energy action |
| Closed Loop | Understand → Decide → Act → Measure → Improve |
