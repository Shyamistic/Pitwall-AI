"""
PitWall AI — Race Simulation Environment & Overtake Probability Calculator

Simulates a 2-car F1 2026 race with energy dynamics, providing:
1. A training environment for the DQN agent
2. A real-time race replay engine for the demo
3. An overtake probability model

Energy Model (F1 2026 Regulations):
- 50/50 ICE/Electric power split
- SOC range: 0-100% (4 MJ energy store)
- Deploy: drains ~3% SOC per lap section, gives ~0.3s/lap advantage
- Harvest: charges ~4% SOC per lap section, costs ~0.4s/lap
- Override: drains ~8% SOC per activation, gives ~0.5s instant boost
- Super-clipping: harvest while at full throttle (high straight speed variance)
- Derate: when SOC < 5%, car loses ~1.5s/lap (power-limited)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from enum import IntEnum

from .hmm_engine import OpponentHMM, Observation, ObsLevel, ERSState, TelemetryQuantizer
from .dqn_agent import EnergyDQNAgent, RaceState, EnergyAction, compute_reward


# ============ CONFIGURATION ============

@dataclass
class RaceConfig:
    """Configuration for a simulated race."""
    total_laps: int = 30
    base_lap_time: float = 82.0      # seconds (e.g., Monza)
    lap_time_variance: float = 0.3   # Natural variance
    sectors_per_lap: int = 3

    # Energy dynamics
    soc_deploy_cost: float = 0.03    # SOC drained per DEPLOY action (per lap)
    soc_harvest_gain: float = 0.04   # SOC gained per HARVEST action (per lap)
    soc_hold_change: float = -0.005  # Slight drain in HOLD (parasitic losses)
    soc_override_cost: float = 0.08  # Heavy drain for Override boost

    # Lap time effects
    deploy_time_gain: float = 0.30   # Seconds saved by deploying
    harvest_time_cost: float = 0.40  # Seconds lost by harvesting
    override_time_gain: float = 0.50 # Seconds saved by Override (massive)
    derate_time_cost: float = 1.50   # Seconds lost when power-limited

    # Tyre degradation
    tyre_deg_per_lap: float = 0.015  # Grip loss per lap (linear approx)

    # Overtake dynamics
    overtake_gap_threshold: float = 1.0  # Seconds: Override available below this
    overtake_success_gap: float = 0.3    # If gap < this after deploy, overtake succeeds

    # Opponent behavior (simple AI for training)
    opponent_aggression: float = 0.6  # 0=conservative, 1=always deploy


# ============ CAR STATE ============

@dataclass
class CarState:
    """State of a car during the race."""
    soc: float = 0.80               # State of charge (0-1)
    position: int = 1               # Race position (1=leading)
    lap_number: int = 0
    cumulative_time: float = 0.0    # Total race time
    tyre_condition: float = 1.0     # Grip (1=fresh, 0=destroyed)
    last_lap_time: float = 82.0
    is_derated: bool = False        # Currently power-limited
    laps_on_tyre: int = 0

    def clone(self) -> "CarState":
        return CarState(
            soc=self.soc, position=self.position,
            lap_number=self.lap_number, cumulative_time=self.cumulative_time,
            tyre_condition=self.tyre_condition, last_lap_time=self.last_lap_time,
            is_derated=self.is_derated, laps_on_tyre=self.laps_on_tyre,
        )


# ============ LAP RESULT ============

@dataclass
class LapResult:
    """Result of simulating one lap."""
    lap_number: int
    ego_action: EnergyAction
    ego_lap_time: float
    ego_soc: float
    ego_derated: bool
    opponent_true_state: ERSState
    opponent_lap_time: float
    opponent_soc: float
    gap: float                      # Ego to opponent (positive = behind)
    overtake_occurred: bool
    got_overtaken: bool
    overtake_probability: float
    ai_recommendation: EnergyAction
    reward: float
    belief_state: dict


# ============ OVERTAKE PROBABILITY CALCULATOR ============

class OvertakeProbabilityCalculator:
    """
    Calculates real-time probability of a successful overtake.

    Based on logistic regression with hand-tuned weights derived from
    F1 overtake statistics and 2026 energy dynamics.

    P(overtake) = sigmoid(w·x + b)

    Features:
    - Gap proximity (closer = higher chance)
    - Energy advantage (more SOC = can push harder)
    - Tyre advantage (better grip = can brake later)
    - Overtake zone flag (straights favor passing)
    - Override availability (massive boost when < 1s)
    """

    def __init__(self):
        # Weights (tuned to produce realistic 5-25% baseline, 60-90% with Override)
        self.w_gap = 3.5         # Closer gap → higher probability
        self.w_energy = 2.0      # Energy advantage → higher probability
        self.w_tyre = 1.5        # Better tyres → higher probability
        self.w_zone = 1.2        # Being in overtake zone helps
        self.w_override = 2.8    # Override mode is the biggest factor
        self.bias = -3.0         # Base bias (makes overtake unlikely by default)

    def calculate(
        self,
        gap_seconds: float,
        own_soc: float,
        opponent_soc_estimate: float,
        own_tyre_condition: float,
        opponent_tyre_estimate: float = 0.7,
        is_overtake_zone: bool = False,
        can_override: bool = False,
    ) -> float:
        """
        Calculate overtake probability.

        Args:
            gap_seconds: Time gap to car ahead (smaller = closer)
            own_soc: Our battery SOC (0-1)
            opponent_soc_estimate: Estimated opponent SOC from HMM
            own_tyre_condition: Our tyre grip (0-1)
            opponent_tyre_estimate: Estimated opponent tyre condition
            is_overtake_zone: Currently on a straight / DRS zone
            can_override: Gap < 1 second (Override Mode available)

        Returns:
            Probability (0-1) of successful overtake
        """
        # Feature computation
        gap_feature = max(0, 1.0 - gap_seconds / 3.0)  # Normalize: 0s=1.0, 3s+=0.0
        energy_advantage = own_soc - opponent_soc_estimate
        tyre_advantage = own_tyre_condition - opponent_tyre_estimate
        zone_feature = 1.0 if is_overtake_zone else 0.0
        override_feature = 1.0 if can_override else 0.0

        # Linear combination
        logit = (
            self.w_gap * gap_feature +
            self.w_energy * energy_advantage +
            self.w_tyre * tyre_advantage +
            self.w_zone * zone_feature +
            self.w_override * override_feature +
            self.bias
        )

        # Sigmoid
        probability = 1.0 / (1.0 + np.exp(-logit))
        return float(np.clip(probability, 0.0, 1.0))

    def classify(self, probability: float) -> str:
        """Classify probability into action recommendation."""
        if probability >= 0.65:
            return "ATTACK"
        elif probability >= 0.35:
            return "PREPARE"
        else:
            return "HOLD"


# ============ RACE ENVIRONMENT ============

class RaceEnvironment:
    """
    2-car race simulation environment.

    Manages:
    - Ego car (controlled by our DQN agent)
    - Opponent car (controlled by a simple strategy)
    - Energy dynamics per F1 2026 regulations
    - Gap tracking and overtake mechanics
    - Integration with HMM for opponent state inference
    """

    def __init__(self, config: Optional[RaceConfig] = None, seed: int = 42):
        self.config = config or RaceConfig()
        self.rng = np.random.default_rng(seed)

        # Initialize cars
        self.ego = CarState(soc=0.80, position=2)  # Start behind
        self.opponent = CarState(soc=0.80, position=1)

        # Gap tracking (positive = ego is behind opponent)
        self.gap: float = 1.5  # Start 1.5 seconds behind

        # AI components
        self.hmm = OpponentHMM()
        self.agent = EnergyDQNAgent()
        self.overtake_calc = OvertakeProbabilityCalculator()
        self.quantizer = TelemetryQuantizer()

        # History
        self.lap_results: list[LapResult] = []
        self._current_lap = 0

    def reset(self, seed: Optional[int] = None) -> RaceState:
        """Reset environment for a new race."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.ego = CarState(soc=0.80, position=2)
        self.opponent = CarState(soc=0.80, position=1)
        self.gap = 1.5
        self.hmm.reset()
        self.lap_results.clear()
        self._current_lap = 0

        return self._build_state()

    def step(self, action: Optional[EnergyAction] = None) -> LapResult:
        """
        Simulate one lap.

        If action is None, the DQN agent selects the action.
        Returns the lap result with all telemetry.
        """
        self._current_lap += 1

        # Build current state
        state = self._build_state()

        # Get AI recommendation (even if human overrides)
        ai_action = self.agent.select_action(state)

        # Use provided action or AI's choice
        ego_action = action if action is not None else ai_action

        # Simulate opponent behavior
        opponent_action = self._opponent_policy()
        opponent_true_state = self._get_opponent_ers_state()

        # Apply energy dynamics to ego car
        ego_lap_delta = self._apply_action(self.ego, ego_action)

        # Apply energy dynamics to opponent
        opp_lap_delta = self._apply_opponent_action(opponent_action)

        # Calculate lap times
        ego_base = self.config.base_lap_time + self.rng.normal(0, self.config.lap_time_variance)
        opp_base = self.config.base_lap_time + self.rng.normal(0, self.config.lap_time_variance)

        # Tyre degradation effect
        ego_tyre_penalty = (1.0 - self.ego.tyre_condition) * 1.5
        opp_tyre_penalty = (1.0 - self.opponent.tyre_condition) * 1.5

        ego_lap_time = ego_base + ego_tyre_penalty + ego_lap_delta
        opp_lap_time = opp_base + opp_tyre_penalty + opp_lap_delta

        # Update gap
        time_diff = ego_lap_time - opp_lap_time
        self.gap += time_diff

        # Overtake mechanics
        overtake_prob = self.overtake_calc.calculate(
            gap_seconds=max(0, self.gap),
            own_soc=self.ego.soc,
            opponent_soc_estimate=self.opponent.soc * 0.8 + 0.2 * self.rng.random(),  # Noisy estimate
            own_tyre_condition=self.ego.tyre_condition,
            is_overtake_zone=self.rng.random() > 0.5,
            can_override=self.gap < self.config.overtake_gap_threshold and self.gap > 0,
        )

        overtake_occurred = False
        got_overtaken = False

        # Check overtake (ego passes opponent)
        if self.gap <= 0 and self.ego.position > self.opponent.position:
            if self.rng.random() < overtake_prob:
                overtake_occurred = True
                self.ego.position, self.opponent.position = self.opponent.position, self.ego.position
                self.gap = abs(self.gap)  # Now ahead

        # Check got overtaken (opponent passes ego) — simplified
        if self.gap > 3.0 and self.ego.position < self.opponent.position:
            got_overtaken = True

        # Degrade tyres
        self.ego.tyre_condition = max(0.3, self.ego.tyre_condition - self.config.tyre_deg_per_lap)
        self.opponent.tyre_condition = max(0.3, self.opponent.tyre_condition - self.config.tyre_deg_per_lap * 0.95)
        self.ego.laps_on_tyre += 1
        self.opponent.laps_on_tyre += 1

        # Update HMM with opponent observation
        obs = self._generate_opponent_observation(opponent_action, opponent_true_state)
        belief = self.hmm.update(obs)

        # Update cumulative times
        self.ego.last_lap_time = ego_lap_time
        self.ego.cumulative_time += ego_lap_time
        self.ego.lap_number = self._current_lap
        self.opponent.last_lap_time = opp_lap_time
        self.opponent.cumulative_time += opp_lap_time
        self.opponent.lap_number = self._current_lap

        # Compute reward
        lap_time_improvement = -ego_lap_delta / self.config.deploy_time_gain  # Normalized
        reward = compute_reward(
            action=ego_action,
            state=state,
            lap_time_delta=lap_time_improvement,
            overtake_success=overtake_occurred,
            overtake_failure=(ego_action == EnergyAction.OVERRIDE and not overtake_occurred and self.gap < 1.0),
            got_overtaken=got_overtaken,
            derate_occurred=self.ego.is_derated,
            new_soc=self.ego.soc,
        )

        # Build result
        result = LapResult(
            lap_number=self._current_lap,
            ego_action=ego_action,
            ego_lap_time=ego_lap_time,
            ego_soc=self.ego.soc,
            ego_derated=self.ego.is_derated,
            opponent_true_state=opponent_true_state,
            opponent_lap_time=opp_lap_time,
            opponent_soc=self.opponent.soc,
            gap=self.gap,
            overtake_occurred=overtake_occurred,
            got_overtaken=got_overtaken,
            overtake_probability=overtake_prob,
            ai_recommendation=ai_action,
            reward=reward,
            belief_state=belief.to_dict(),
        )

        self.lap_results.append(result)
        return result

    def _build_state(self) -> RaceState:
        """Build the DQN state vector from current race state."""
        belief = self.hmm.belief
        return RaceState(
            own_soc=self.ego.soc,
            opp_p_high=belief.p_high,
            opp_p_medium=belief.p_medium,
            opp_p_low_harvest=belief.p_low_harvest,
            opp_p_low_derate=belief.p_low_derate,
            gap_ahead=max(0, self.gap) if self.ego.position > self.opponent.position else 0.0,
            gap_behind=max(0, -self.gap) if self.ego.position < self.opponent.position else 0.0,
            lap_fraction=0.5,  # Mid-lap approximation
            lap_progress=self._current_lap / self.config.total_laps,
            tyre_condition=self.ego.tyre_condition,
            is_overtake_zone=float(self.rng.random() > 0.6),
            can_override=float(0 < self.gap < self.config.overtake_gap_threshold),
        )

    def _apply_action(self, car: CarState, action: EnergyAction) -> float:
        """Apply energy action to a car. Returns lap time delta (negative = faster)."""
        cfg = self.config

        if action == EnergyAction.DEPLOY:
            car.soc = max(0, car.soc - cfg.soc_deploy_cost)
            car.is_derated = car.soc < 0.05
            if car.is_derated:
                return cfg.derate_time_cost
            return -cfg.deploy_time_gain

        elif action == EnergyAction.HARVEST:
            car.soc = min(1.0, car.soc + cfg.soc_harvest_gain)
            car.is_derated = False
            return cfg.harvest_time_cost

        elif action == EnergyAction.HOLD:
            car.soc = max(0, car.soc + cfg.soc_hold_change)
            car.is_derated = car.soc < 0.05
            return 0.0

        elif action == EnergyAction.OVERRIDE:
            if self.gap < cfg.overtake_gap_threshold and self.gap > 0:
                car.soc = max(0, car.soc - cfg.soc_override_cost)
                car.is_derated = car.soc < 0.05
                return -cfg.override_time_gain
            else:
                # Override not available, fall back to deploy
                car.soc = max(0, car.soc - cfg.soc_deploy_cost)
                return -cfg.deploy_time_gain

        return 0.0

    def _apply_opponent_action(self, action: str) -> float:
        """Apply action to opponent car."""
        cfg = self.config
        if action == "deploy":
            self.opponent.soc = max(0, self.opponent.soc - cfg.soc_deploy_cost)
            self.opponent.is_derated = self.opponent.soc < 0.05
            if self.opponent.is_derated:
                return cfg.derate_time_cost
            return -cfg.deploy_time_gain
        elif action == "harvest":
            self.opponent.soc = min(1.0, self.opponent.soc + cfg.soc_harvest_gain)
            return cfg.harvest_time_cost
        return 0.0

    def _opponent_policy(self) -> str:
        """Simple opponent strategy for training."""
        cfg = self.config

        # Critical: must harvest
        if self.opponent.soc < 0.15:
            return "harvest"

        # Aggressive deployment probability
        if self.rng.random() < cfg.opponent_aggression:
            if self.opponent.soc > 0.3:
                return "deploy"

        # Harvest if getting low
        if self.opponent.soc < 0.4:
            return "harvest"

        # Random mix
        return self.rng.choice(["deploy", "harvest", "hold"], p=[0.3, 0.3, 0.4])

    def _get_opponent_ers_state(self) -> ERSState:
        """Determine the true ERS state of the opponent."""
        soc = self.opponent.soc
        if soc > 0.8:
            return ERSState.HIGH
        elif soc > 0.4:
            return ERSState.MEDIUM
        elif self.opponent.is_derated:
            return ERSState.LOW_DERATE
        else:
            return ERSState.LOW_HARVEST

    def _generate_opponent_observation(
        self, action: str, true_state: ERSState
    ) -> Observation:
        """Generate noisy observation of opponent based on their true state and action."""
        # Base observations from state
        if true_state == ERSState.HIGH:
            speed = self.rng.choice([0, 0, 1])
            sector = self.rng.choice([0, 0, 1])
            straight_var = self.rng.choice([0, 0, 1])
        elif true_state == ERSState.MEDIUM:
            speed = self.rng.choice([0, 1, 1, 2])
            sector = self.rng.choice([0, 1, 1, 2])
            straight_var = self.rng.choice([0, 1, 1])
        elif true_state == ERSState.LOW_HARVEST:
            speed = self.rng.choice([1, 2, 2, 2])
            sector = self.rng.choice([1, 2, 2])
            straight_var = self.rng.choice([1, 2, 2, 2])  # High variance = super-clipping
        else:  # LOW_DERATE
            speed = self.rng.choice([2, 2, 2, 1])
            sector = self.rng.choice([2, 2, 2])
            straight_var = self.rng.choice([1, 2, 2])

        # Gap change based on relative performance
        if action == "deploy":
            gap_obs = self.rng.choice([0, 0, 1])  # CLOSING
        elif action == "harvest":
            gap_obs = self.rng.choice([1, 2, 2])  # OPENING
        else:
            gap_obs = self.rng.choice([0, 1, 1])  # STABLE

        # Throttle from action
        if action == "deploy":
            throttle = self.rng.choice([0, 0, 1])
        elif action == "harvest":
            throttle = self.rng.choice([1, 2, 2])
        else:
            throttle = self.rng.choice([0, 1, 1])

        return Observation(
            speed_delta=ObsLevel(speed),
            sector_delta=ObsLevel(sector),
            throttle_pattern=ObsLevel(throttle),
            gap_change=ObsLevel(gap_obs),
            straight_speed_var=ObsLevel(straight_var),
        )

    @property
    def is_done(self) -> bool:
        """Check if race is complete."""
        return self._current_lap >= self.config.total_laps

    def get_summary(self) -> dict:
        """Get race summary statistics."""
        if not self.lap_results:
            return {}

        ego_actions = [r.ego_action for r in self.lap_results]
        ai_actions = [r.ai_recommendation for r in self.lap_results]

        # AI vs Driver comparison (how many laps they agreed)
        agreement = sum(1 for e, a in zip(ego_actions, ai_actions) if e == a)

        return {
            "total_laps": len(self.lap_results),
            "final_gap": self.gap,
            "ego_final_soc": self.ego.soc,
            "opponent_final_soc": self.opponent.soc,
            "ego_position": self.ego.position,
            "overtakes": sum(1 for r in self.lap_results if r.overtake_occurred),
            "got_overtaken": sum(1 for r in self.lap_results if r.got_overtaken),
            "derate_laps": sum(1 for r in self.lap_results if r.ego_derated),
            "total_reward": sum(r.reward for r in self.lap_results),
            "avg_overtake_prob": np.mean([r.overtake_probability for r in self.lap_results]),
            "action_distribution": {
                a.label: ego_actions.count(a) for a in EnergyAction
            },
            "ai_agreement_rate": agreement / len(self.lap_results) if self.lap_results else 0,
            "hmm_accuracy": self.hmm.get_accuracy(
                [r.opponent_true_state for r in self.lap_results]
            ),
        }

    def to_replay_data(self) -> list[dict]:
        """Convert race results to replay-friendly format for dashboard streaming."""
        return [
            {
                "lap": r.lap_number,
                "ego_action": r.ego_action.label,
                "ego_action_emoji": r.ego_action.emoji,
                "ai_recommendation": r.ai_recommendation.label,
                "ego_soc": round(r.ego_soc * 100, 1),
                "opponent_soc": round(r.opponent_soc * 100, 1),
                "gap": round(r.gap, 2),
                "overtake_probability": round(r.overtake_probability * 100, 1),
                "overtake_occurred": r.overtake_occurred,
                "ego_lap_time": round(r.ego_lap_time, 3),
                "opponent_lap_time": round(r.opponent_lap_time, 3),
                "ego_derated": r.ego_derated,
                "belief_state": r.belief_state,
                "reward": round(r.reward, 2),
                "opponent_true_state": r.opponent_true_state.label,
            }
            for r in self.lap_results
        ]
