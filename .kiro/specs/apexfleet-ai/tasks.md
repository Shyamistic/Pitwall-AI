# PitWall AI — Implementation Tasks

## Phase 0: Pre-Hackathon (NOW → Aug 30)

### Task 0.1: HMM Engine
- [ ] Define 4-state, 5-observation HMM structure
- [ ] Implement Forward algorithm for real-time belief update
- [ ] Implement Viterbi for most-likely sequence
- [ ] Define transition matrix A (physics-justified)
- [ ] Define emission matrix B (telemetry-based)
- [ ] Implement counter-harvest trap detector
- [ ] Test on synthetic 20-lap race → verify >85% accuracy

### Task 0.2: DQN Agent
- [ ] Define 12-dim state space and 4 discrete actions
- [ ] Implement DQN network (64→64→4) in PyTorch
- [ ] Implement replay buffer (50K transitions)
- [ ] Define reward function (lap gain + conservation + overtake)
- [ ] Build training loop with epsilon-greedy
- [ ] Train on simulated races (10K episodes, ~30 min on CPU)
- [ ] Compare vs baselines: random, greedy-deploy, fixed-schedule

### Task 0.3: Race Simulation
- [ ] Build race environment (2 cars, N laps, energy + tyre model)
- [ ] Integrate FastF1 data for realistic telemetry
- [ ] Implement 2026 rules: 50/50 split, Override Mode, super-clipping
- [ ] Generate synthetic training data (5K+ races)
- [ ] Build replay system (stream race at configurable speed)

### Task 0.4: Hardware
- [ ] Wire WS2812B LED strip to ESP32 (GPIO 5 + 5V power)
- [ ] Test FastLED animations (drain/fill/flash)
- [ ] Wire 3 large LEDs (green/yellow/red) as traffic light
- [ ] Connect OLED via I2C (GPIO 22/23)
- [ ] Wire 3 buttons (DEPLOY/HARVEST/OVERRIDE)
- [ ] Wire buzzer (GPIO 25)
- [ ] Implement WebSocket client on ESP32
- [ ] Test: server sends JSON → LEDs respond < 500ms
- [ ] Build enclosure (cardboard or 3D-printed "pit wall console")

### Task 0.5: Dashboard Skeleton
- [ ] Scaffold React app (dark theme, F1-inspired)
- [ ] Create Energy Gauge component (animated SOC bar)
- [ ] Create Overtake Probability Gauge (radial)
- [ ] Create HMM Belief State bars
- [ ] Create Recommendation Feed (scrolling)
- [ ] Create Race Timeline (lap-by-lap dots)
- [ ] Create AI vs Driver Scoreboard
- [ ] Implement WebSocket connection for real-time updates
- [ ] Add F1/Fleet mode toggle

### Task 0.6: Devfolio Submission (Before Aug 30)
- [ ] Write 300-word description
- [ ] Include screenshots of early prototype
- [ ] Submit on Devfolio before deadline

---

## Phase 1: Hackathon Day — Hour 0-8 (Core Engine)

### Task 1.1: Backend + Integration
- [ ] FastAPI server with WebSocket endpoints
- [ ] Wire HMM + DQN + Overtake into pipeline
- [ ] Race replay endpoint (streams lap data at configurable speed)
- [ ] Hardware controller WebSocket bridge
- [ ] API: /start-race, /get-state, /get-recommendation, /mode-switch

### Task 1.2: Data Pipeline
- [ ] Load FastF1 race data (pre-cached)
- [ ] Extract per-lap features: speed, gap, sector times
- [ ] Generate HMM observations from telemetry
- [ ] Feed into real-time simulation loop

### Task 1.3: Hardware Sync
- [ ] Connect ESP32 to venue WiFi
- [ ] Verify LED strip responds to WebSocket commands
- [ ] Test buzzer alerting on overtake window
- [ ] Test button presses received by server

---

## Phase 2: Hackathon Day — Hour 8-16 (Features)

### Task 2.1: AI vs Driver Comparison
- [ ] Log actual driver actions from FastF1 data
- [ ] Compare AI recommendations vs actual decisions
- [ ] Score: correct/incorrect per lap
- [ ] Display running tally on dashboard

### Task 2.2: Overtake + Counter-Trap
- [ ] Implement overtake probability calculation
- [ ] Implement counter-harvest trap detection alert
- [ ] Wire alerts to buzzer and dashboard
- [ ] Create replay clips of key moments

### Task 2.3: Fleet/Grid Mode
- [ ] Implement mode toggle (rename concepts in UI)
- [ ] Map F1 → commercial energy terminology
- [ ] Show ₹ savings from AI dispatch vs naive
- [ ] Add market size reference in UI

---

## Phase 3: Hackathon Day — Hour 16-22 (Dashboard + Polish)

### Task 3.1: Dashboard Live Integration
- [ ] Connect all panels to WebSocket stream
- [ ] Animate energy gauge (smooth transitions)
- [ ] Animate overtake probability gauge
- [ ] Scrolling recommendation feed
- [ ] Race timeline with dot indicators
- [ ] F1/Fleet toggle switch

### Task 3.2: Visual Polish
- [ ] PitWall AI branding/logo
- [ ] F1-inspired color scheme (dark + red/green accents)
- [ ] Loading states, error handling
- [ ] Responsive for projector (1920x1080)

### Task 3.3: Hardware Polish
- [ ] Clean up wiring
- [ ] Label buttons (DEPLOY / HARVEST / OVERRIDE)
- [ ] Test full demo flow 3x end-to-end
- [ ] Prepare backup (pre-recorded video)

---

## Phase 4: Hackathon Day — Hour 22-24 (Demo Prep)

### Task 4.1: Demo Rehearsal
- [ ] Practice 5-minute pitch 3x
- [ ] Test hardware + dashboard in sync
- [ ] Prepare FAQ answers for judges
- [ ] Verify projector/screen works
- [ ] Stage the "wow moments" (buzzer, LED drain, override flash)

---

## Team Roles (4 Members)

| Role | Focus |
|------|-------|
| **ML Engineer** | HMM, DQN, training, race simulation |
| **Backend + Integration** | FastAPI, WebSocket, data pipeline, mode toggle |
| **Frontend** | React dashboard, gauges, animations, styling |
| **Hardware + Pitch** | ESP32 firmware, LED control, enclosure, presentation |

---

## Critical Path

```
HMM Engine → DQN Training → Race Sim → Backend Integration → Dashboard + Hardware Sync
```

**If everything fails, make THIS work:**
Pre-trained DQN making recommendations on a race replay → displayed on dashboard + LED strip responding. This single flow = complete demo.

---

## Success Metrics

| Metric | Target | Minimum |
|--------|--------|---------|
| HMM accuracy | >85% | >70% |
| DQN vs baselines | >5% better | >0% (not worse) |
| End-to-end latency | <500ms | <2s |
| Dashboard panels working | 7/7 | 4/7 |
| Hardware responsive | LED + OLED + buzzer | LED strip only |
| AI vs Driver score shown | Live comparison | Static result |
| Fleet mode toggle | Fully relabeled | At least mentioned |
| Demo time | 5 minutes | 4-6 min |
