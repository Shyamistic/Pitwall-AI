# PitWall AI — Technical Design Document

## 1. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                             PITWALL AI ARCHITECTURE                               │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                   │
│  ┌───────────────────┐                    ┌────────────────────────────────────┐ │
│  │  DATA LAYER       │                    │      AI ENGINE (Python)            │ │
│  │                   │                    │                                    │ │
│  │ FastF1 Telemetry  │───────────────────►│  ┌─────────────────────────────┐  │ │
│  │ OpenF1 API        │  Race State        │  │  HMM: Opponent Inference    │  │ │
│  │ Synthetic Sim     │  (per lap)         │  │  • 4 hidden states          │  │ │
│  │                   │                    │  │  • 5 observable signals     │  │ │
│  └───────────────────┘                    │  │  • Viterbi + Forward algo   │  │ │
│                                           │  │  • Counter-harvest detector │  │ │
│                                           │  └──────────────┬──────────────┘  │ │
│                                           │                 │ belief_state     │ │
│                                           │  ┌──────────────▼──────────────┐  │ │
│                                           │  │  DQN: Energy Policy         │  │ │
│                                           │  │  • State: 12-dim vector     │  │ │
│                                           │  │  • Actions: 4 discrete      │  │ │
│                                           │  │  • Reward: lap_gain + cons  │  │ │
│                                           │  │  • Inference: <10ms         │  │ │
│                                           │  └──────────────┬──────────────┘  │ │
│                                           │                 │ action           │ │
│                                           │  ┌──────────────▼──────────────┐  │ │
│                                           │  │  Overtake Calculator        │  │ │
│                                           │  │  • P(overtake) = f(gap,     │  │ │
│                                           │  │    soc_diff, tyre, sector)  │  │ │
│                                           │  └──────────────┬──────────────┘  │ │
│                                           └─────────────────┼──────────────────┘ │
│                                                             │                     │
│                          ┌──────────────────────────────────┼──────┐             │
│                          │        FastAPI + WebSocket        │      │             │
│                          └──────────┬───────────────────────┼──────┘             │
│                                     │                       │                     │
│              ┌──────────────────────┼───────────────────────┼──────────────┐     │
│              │                      │                       │              │     │
│              ▼                      ▼                       ▼              │     │
│  ┌───────────────────┐  ┌─────────────────────┐  ┌──────────────────┐   │     │
│  │  REACT DASHBOARD  │  │  ESP32 CONTROLLER   │  │  SCORING ENGINE  │   │     │
│  │                   │  │                     │  │                  │   │     │
│  │ • Energy gauge    │  │ • WS2812B LED strip │  │ • AI vs Driver   │   │     │
│  │ • Overtake prob   │  │ • Traffic light LEDs│  │ • Win/loss tally │   │     │
│  │ • HMM belief bars │  │ • OLED display      │  │ • Lap-by-lap    │   │     │
│  │ • Race minimap    │  │ • Buzzer            │  │                  │   │     │
│  │ • Recommendation  │  │ • 3 buttons         │  │                  │   │     │
│  │ • AI vs Driver    │  │ • WiFi WebSocket    │  │                  │   │     │
│  └───────────────────┘  └─────────────────────┘  └──────────────────┘   │     │
│              │                      │                                     │     │
│              └──────────────────────┘─────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## 2. HMM Architecture (Opponent State Inference)

### Hidden States (4):
```
S = {HIGH, MEDIUM, LOW_HARVEST, LOW_DERATE}

HIGH (80-100% SOC):      Full deployment available, aggressive mode
MEDIUM (40-80% SOC):     Normal racing, balanced deploy/harvest
LOW_HARVEST (0-40% SOC): Actively charging, sacrificing speed now for later
LOW_DERATE (0-40% SOC):  Power-limited, cannot deploy, vulnerable
```

### Observable Signals (5):
```
O = {speed_delta, sector_delta, throttle_pattern, gap_change, straight_speed_var}

speed_delta:       Opponent speed vs expected (quantized: FAST/NORMAL/SLOW)
sector_delta:      Sector time vs baseline (FASTER/SAME/SLOWER)
throttle_pattern:  Inferred from speed trace (AGGRESSIVE/NORMAL/LIFTING)
gap_change:        Gap closing/opening trend (CLOSING/STABLE/OPENING)
straight_speed_var: Speed variance on straights (LOW_VAR/MED_VAR/HIGH_VAR)
                   [HIGH_VAR = super-clipping evidence]
```

### Transition Matrix A (4×4):
```python
# P(state_t | state_t-1) — energy tends to deplete, then harvest restores
A = [
    # To:  HIGH   MED    LOW_H  LOW_D
    [0.70, 0.25, 0.03, 0.02],  # From HIGH
    [0.10, 0.60, 0.20, 0.10],  # From MEDIUM
    [0.15, 0.35, 0.45, 0.05],  # From LOW_HARVEST (charging → moves up)
    [0.02, 0.08, 0.30, 0.60],  # From LOW_DERATE (stuck unless harvesting)
]
```

### Emission Matrix B (4×O):
Each state has characteristic observation probabilities. E.g., LOW_HARVEST produces SLOW speed + HIGH straight-speed variance (super-clipping signature).

### Algorithms:
- **Forward Algorithm**: P(O₁...Oₜ | model) — real-time belief update
- **Viterbi**: argmax P(S₁...Sₜ | O₁...Oₜ) — most likely state sequence
- **Counter-Harvest Trap Detection**: If P(LOW_HARVEST) > 0.6 AND gap is stable → opponent is deliberately slowing to bait an attack, will have full energy to defend next lap

## 3. DQN Architecture (Energy Policy)

### State Vector (12 dimensions):
```python
state = [
    own_soc,                    # 0-1 (normalized SOC)
    opponent_p_high,            # HMM belief: P(opponent HIGH)
    opponent_p_medium,          # HMM belief: P(opponent MEDIUM)
    opponent_p_low_harvest,     # HMM belief: P(opponent LOW_HARVEST)
    opponent_p_low_derate,      # HMM belief: P(opponent LOW_DERATE)
    gap_ahead,                  # seconds to car ahead (normalized)
    gap_behind,                 # seconds to car behind (normalized)
    lap_fraction,               # 0-1 (position within lap)
    lap_number_normalized,      # 0-1 (race progress)
    tyre_degradation,           # 0-1 (tyre condition, from XGBoost model)
    is_drs_zone,                # 0 or 1 (in overtake zone?)
    can_override,               # 0 or 1 (gap < 1 second?)
]
```

### Actions (4):
```
A = {DEPLOY, HARVEST, HOLD, OVERRIDE}

DEPLOY:   Maximum electrical power output (drains SOC fast)
HARVEST:  Regenerative braking / super-clip (charges SOC, slows car)
HOLD:     Balanced mode (maintain current SOC, neutral speed impact)
OVERRIDE: Boost mode (only available when gap < 1s, massive deploy)
```

### Reward Function:
```python
reward = (
    + 1.0 * lap_time_improvement          # Faster = better
    + 5.0 * overtake_success               # Successfully passed opponent
    - 3.0 * overtake_failure               # Attempted but failed (wasted energy)
    + 0.5 * energy_conservation_bonus      # Finished lap with SOC > threshold
    - 2.0 * derate_penalty                 # Ran out of energy (power-limited)
    + 2.0 * position_gain                  # Finished race in better position
    - 1.0 * super_clip_vulnerability       # Got passed while harvesting
)
```

### Network Architecture:
```
Input (12) → Dense(64, ReLU) → Dense(64, ReLU) → Dense(4, Linear)
Total parameters: ~5,000 (extremely lightweight, runs anywhere)
```

### Training:
- Environment: Simulated 2-car race (20 laps)
- Epsilon-greedy exploration: ε decays from 1.0 → 0.05 over 10,000 episodes
- Replay buffer: 50,000 transitions
- Target network update: every 500 steps
- Trained on laptop CPU in < 30 minutes

## 4. Overtake Probability Model

### Formula:
```python
P_overtake = sigmoid(
    w1 * (1.0 - gap_normalized) +        # Closer = higher probability
    w2 * (own_soc - opponent_soc_est) +   # Energy advantage
    w3 * tyre_advantage +                  # Better tyres = can push harder
    w4 * is_straight +                     # Straights favor overtaking
    w5 * can_override +                    # Override available = massive boost
    bias
)

# Weights learned from historical overtake data (FastF1)
# Or hand-tuned: w1=3.0, w2=2.0, w3=1.5, w4=1.0, w5=2.5, bias=-2.0
```

### Output:
- 0-30%: LOW (red) — "HOLD, save energy"
- 30-60%: MEDIUM (yellow) — "PREPARE, build energy"
- 60-100%: HIGH (green) — "ATTACK NOW" + buzzer

## 5. Race Simulation Environment

### Data Sources:
1. **FastF1 Historical**: Real 2024 race data with per-lap telemetry
2. **Synthetic 2026 Mode**: Simulated energy dynamics matching 2026 regulations
3. **OpenF1 API**: Real-time data for live race integration (stretch goal)

### Simulation Loop:
```python
for lap in range(total_laps):
    # 1. Update telemetry observations
    observations = get_lap_telemetry(lap, driver, opponent)
    
    # 2. HMM: Infer opponent state
    belief_state = hmm.update(observations)
    
    # 3. Build state vector
    state = build_state(own_car, belief_state, gap, tyre, track)
    
    # 4. DQN: Select action
    action = dqn.select_action(state)
    
    # 5. Calculate overtake probability
    p_overtake = overtake_calculator(gap, own_soc, belief_state, tyre)
    
    # 6. Execute action (update SOC, lap time, gap)
    own_car, outcome = simulate_action(own_car, action, track)
    
    # 7. Score: compare AI decision vs driver's actual decision
    score = compare_with_actual(action, actual_driver_action)
    
    # 8. Broadcast to dashboard + hardware
    broadcast(state, action, p_overtake, belief_state, score)
```

## 6. Hardware Controller Design

### Schematic:
```
ESP32 DevKit V1
├── GPIO 5  → WS2812B LED Strip (30 LEDs, Data In)
├── GPIO 18 → Green LED (DEPLOY indicator)
├── GPIO 19 → Yellow LED (HOLD indicator)
├── GPIO 21 → Red LED (HARVEST indicator)
├── GPIO 22 → OLED SDA (I2C)
├── GPIO 23 → OLED SCL (I2C)
├── GPIO 25 → Buzzer (PWM)
├── GPIO 32 → Button 1 (DEPLOY)
├── GPIO 33 → Button 2 (HARVEST)
├── GPIO 34 → Button 3 (OVERRIDE)
└── WiFi    → WebSocket to server (real-time sync)
```

### LED Strip Behavior:
```
SOC 100%: All 30 LEDs green (full)
SOC 70%:  21 LEDs green, 9 off
SOC 40%:  12 LEDs yellow (caution zone)
SOC 20%:  6 LEDs red (critical, flashing)
SOC 0%:   All off, buzzer alarm

DEPLOYING: LEDs drain from right to left (animated)
HARVESTING: LEDs fill from left to right (animated)
OVERRIDE: All LEDs flash white rapidly (boost mode!)
```

### Communication Protocol:
```json
// Server → ESP32 (WebSocket JSON)
{
    "soc": 72,
    "action": "DEPLOY",
    "p_overtake": 78,
    "gap": 0.8,
    "alert": "OVERRIDE_AVAILABLE",
    "opponent_state": "LOW_HARVEST"
}
```

## 7. Dashboard Layout

```
┌────────────────────────────────────────────────────────────────────────┐
│  PITWALL AI                      [F1 MODE ⚡] [FLEET MODE 🔋]  LAP 14/53│
├───────────────────────────────────┬────────────────────────────────────┤
│                                   │                                    │
│   ┌─ ENERGY STATE ─────────┐     │  ┌─ OVERTAKE PROBABILITY ────┐    │
│   │                        │     │  │                            │    │
│   │  ████████████░░░░░░    │     │  │       ╭────────╮          │    │
│   │  SOC: 72%              │     │  │      │  78%  │           │    │
│   │  Mode: DEPLOYING ←     │     │  │       ╰────────╯          │    │
│   │                        │     │  │    ▲ ATTACK NOW            │    │
│   │  [Deploy→] ←←←←       │     │  │                            │    │
│   └────────────────────────┘     │  └────────────────────────────┘    │
│                                   │                                    │
│   ┌─ HMM BELIEF STATE ────┐     │  ┌─ AI RECOMMENDATION ───────┐    │
│   │                        │     │  │                            │    │
│   │  HIGH:    ██░░ 22%     │     │  │  ⚡ "DEPLOY at Turn 4"    │    │
│   │  MEDIUM:  ████ 45%     │     │  │  ⚠️ "Opponent harvesting" │    │
│   │  LOW_H:   █░░░ 28%     │     │  │  🔴 "Counter-trap risk"   │    │
│   │  LOW_D:   ░░░░  5%     │     │  │                            │    │
│   │                        │     │  │  Score: AI 8 - Driver 5    │    │
│   └────────────────────────┘     │  └────────────────────────────┘    │
│                                   │                                    │
├───────────────────────────────────┴────────────────────────────────────┤
│  RACE TIMELINE ──────────────────────────────────────────────────────  │
│  L1  L2  L3  L4  L5  L6  L7  L8  L9  L10 L11 L12 L13 [L14] ...      │
│  ○   ○   ●   ○   ●   ○   ○   ●   ○   ○   ●   ○   ○   ◉            │
│  D   H   D   H   D   H   H   O   H   H   D   H   D   D  ← AI acts  │
│  D   D   D   H   D   D   H   D   H   H   D   D   D   H  ← Driver   │
└────────────────────────────────────────────────────────────────────────┘
```

## 8. Demo Scenario (5 Minutes)

**Setup:** Laptop + ESP32 PitWall Controller (LED strip + OLED + buttons + buzzer)

**Flow:**

1. **[0:00-0:30] Hook:** "In 2026, F1 drivers became hostages to AI. Their race results are decided by energy algorithms. We built the algorithm that should be making those decisions."

2. **[0:30-1:00] Start Race Replay:** Dashboard shows Lap 1 beginning. LED strip full green. "Watch — 72% SOC, 53 laps to go. The AI needs to BUDGET this energy."

3. **[1:00-2:00] HMM Detection:** "Lap 5: opponent slows on the straight. Super-clipping? Or is it a trap? Our HMM says 73% chance they're harvesting. HOLD — they'll be slow now but fast later."

4. **[2:00-2:45] Overtake Window:** Gap closes to 0.8s. BUZZER sounds. Green LED. OLED: "ATTACK! 82%". "The AI says OVERRIDE. Deploy everything. 350kW boost. LED strip drains FAST." [LED animation visible]

5. **[2:45-3:30] Counter-Harvest Trap:** "But wait — Lap 9: opponent DELIBERATELY slows. The naive driver attacks. We detect the trap via HMM. RED LED: HOLD. They have 90% SOC waiting to defend."

6. **[3:30-4:00] Score:** "After 20 laps: AI made 14 correct calls, driver made 9. AI gained 1.2 seconds over the race. That's a position on the grid."

7. **[4:00-4:30] Mode Switch → Fleet/Grid:** Toggle to Fleet Mode. "Same algorithm: when does an EV fleet CHARGE (harvest) vs DELIVER (deploy)? When does a grid battery STORE vs DISPATCH? Same math. ₹3.49L Cr market."

8. **[4:30-5:00] Close:** "F1 drivers are hostages to energy AI. We built the AI that sets them free. And then we pointed it at India's biggest energy challenge."

## 9. Commercial Pivot Mapping

| F1 Concept | Grid Storage (BESS) | EV Fleet |
|---|---|---|
| SOC (State of Charge) | Battery SOC | Vehicle battery SOC |
| DEPLOY | Discharge to grid (sell at peak) | Drive/deliver (earn revenue) |
| HARVEST | Charge from grid (buy at trough) | Charge at station (off-peak) |
| OVERRIDE | Emergency dispatch (grid stress) | Urgent delivery (premium fare) |
| Opponent Inference (HMM) | Market price prediction | Demand forecasting |
| Super-clipping | Curtail solar/wind for later dispatch | Slow drive to conserve for last-mile |
| Counter-harvest trap | False signal in energy trading | Competitor behavior in market |

## 10. Technology Decisions

| Component | Choice | Rationale |
|---|---|---|
| HMM | Custom (NumPy/SciPy) | Full control, transparent matrices, <5ms |
| DQN | PyTorch (tiny network) | <10ms inference, easy training, ~5K params |
| Race Data | FastF1 + Synthetic | Real telemetry + custom 2026 sim |
| Backend | FastAPI + WebSocket | Real-time streaming, Python-native |
| Frontend | React + Plotly + Canvas | Rich animations, gauges, real-time |
| Hardware | ESP32 + WS2812B + OLED + buttons | ₹750 total, WiFi built-in |
| Overtake Model | Logistic regression (hand-tuned) | Interpretable, instant inference |
