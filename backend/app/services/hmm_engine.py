"""
PitWall AI — Hidden Markov Model Engine for Opponent State Inference

Implements a 4-state HMM to infer an opponent's hidden battery state
(ERS State of Charge + deployment mode) from 5 publicly observable
telemetry signals.

Architecture based on:
    "Opponent State Inference Under Partial Observability: An HMM-POMDP
     Framework for 2026 Formula 1 Energy Strategy" (arxiv 2603.01290)

Hidden States (4):
    HIGH         (80-100% SOC) — Full energy, can deploy aggressively
    MEDIUM       (40-80% SOC)  — Normal racing, balanced
    LOW_HARVEST  (0-40% SOC)   — Actively charging (super-clipping)
    LOW_DERATE   (0-40% SOC)   — Power-limited, vulnerable

Observable Signals (5), each quantized to 3 levels:
    speed_delta       — FAST / NORMAL / SLOW
    sector_delta      — FASTER / SAME / SLOWER
    throttle_pattern  — AGGRESSIVE / NORMAL / LIFTING
    gap_change        — CLOSING / STABLE / OPENING
    straight_speed_var — LOW_VAR / MED_VAR / HIGH_VAR
"""

import numpy as np
from enum import IntEnum
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger


# ============ ENUMS ============

class ERSState(IntEnum):
    """Hidden ERS states."""
    HIGH = 0          # 80-100% SOC
    MEDIUM = 1        # 40-80% SOC
    LOW_HARVEST = 2   # 0-40% SOC, actively charging
    LOW_DERATE = 3    # 0-40% SOC, power-limited

    @property
    def label(self) -> str:
        return ["HIGH", "MEDIUM", "LOW_HARVEST", "LOW_DERATE"][self.value]


class ObsLevel(IntEnum):
    """Quantized observation levels (3 levels per signal)."""
    LEVEL_0 = 0  # FAST / FASTER / AGGRESSIVE / CLOSING / LOW_VAR
    LEVEL_1 = 1  # NORMAL / SAME / NORMAL / STABLE / MED_VAR
    LEVEL_2 = 2  # SLOW / SLOWER / LIFTING / OPENING / HIGH_VAR


# ============ DATA CLASSES ============

@dataclass
class BeliefState:
    """Probability distribution over opponent's hidden ERS states."""
    probabilities: np.ndarray = field(default_factory=lambda: np.array([0.25, 0.50, 0.15, 0.10]))
    most_likely: ERSState = ERSState.MEDIUM
    confidence: float = 0.5
    counter_harvest_trap_risk: float = 0.0
    lap_number: int = 0

    @property
    def p_high(self) -> float:
        return float(self.probabilities[ERSState.HIGH])

    @property
    def p_medium(self) -> float:
        return float(self.probabilities[ERSState.MEDIUM])

    @property
    def p_low_harvest(self) -> float:
        return float(self.probabilities[ERSState.LOW_HARVEST])

    @property
    def p_low_derate(self) -> float:
        return float(self.probabilities[ERSState.LOW_DERATE])

    def to_dict(self) -> dict:
        return {
            "p_high": round(self.p_high, 3),
            "p_medium": round(self.p_medium, 3),
            "p_low_harvest": round(self.p_low_harvest, 3),
            "p_low_derate": round(self.p_low_derate, 3),
            "most_likely": self.most_likely.label,
            "confidence": round(self.confidence, 3),
            "counter_harvest_trap_risk": round(self.counter_harvest_trap_risk, 3),
            "lap": self.lap_number,
        }


@dataclass
class Observation:
    """A single set of observable telemetry signals (quantized)."""
    speed_delta: ObsLevel        # How fast vs expected
    sector_delta: ObsLevel       # Sector time vs baseline
    throttle_pattern: ObsLevel   # Throttle behavior
    gap_change: ObsLevel         # Gap trend
    straight_speed_var: ObsLevel # Speed variance on straights (super-clip indicator)

    def as_tuple(self) -> tuple:
        return (
            self.speed_delta.value,
            self.sector_delta.value,
            self.throttle_pattern.value,
            self.gap_change.value,
            self.straight_speed_var.value,
        )

    def as_index(self) -> int:
        """Convert 5-signal observation to a single index (0-242, 3^5=243 total)."""
        vals = self.as_tuple()
        idx = 0
        for i, v in enumerate(vals):
            idx += v * (3 ** i)
        return idx


# ============ HMM ENGINE ============

class OpponentHMM:
    """
    Hidden Markov Model for inferring opponent ERS state.

    Uses the Forward algorithm for real-time belief state updates
    and Viterbi for most-likely state sequence decoding.

    The transition and emission matrices are designed with physical
    justification based on F1 2026 energy dynamics:
    - Energy depletes under deployment → HIGH → MEDIUM → LOW
    - Harvesting restores energy → LOW_HARVEST → MEDIUM → HIGH
    - Derate occurs when harvest is insufficient → LOW_DERATE (stuck)
    """

    N_STATES = 4
    N_OBS_PER_SIGNAL = 3
    N_SIGNALS = 5
    N_OBS_TOTAL = 3 ** 5  # 243 possible observations

    def __init__(self):
        # Initial state distribution (π)
        # Most likely: opponent starts with medium-high energy
        self.pi = np.array([0.30, 0.45, 0.15, 0.10])

        # Transition matrix A[i][j] = P(state_j at t | state_i at t-1)
        # Physics: energy depletes over time unless harvesting
        self.A = np.array([
            # To:   HIGH   MED    LOW_H  LOW_D
            [0.65, 0.28, 0.05, 0.02],  # From HIGH (tends to deplete)
            [0.10, 0.55, 0.25, 0.10],  # From MEDIUM (can go either way)
            [0.20, 0.40, 0.35, 0.05],  # From LOW_HARVEST (charging → moves up)
            [0.03, 0.10, 0.27, 0.60],  # From LOW_DERATE (stuck unless forced harvest)
        ])

        # Emission probabilities B[state][obs_index]
        # Built from per-signal emission matrices combined
        self._build_emission_matrix()

        # Running state
        self._belief: np.ndarray = self.pi.copy()
        self._history: list[BeliefState] = []
        self._obs_history: list[Observation] = []
        self._lap_count: int = 0

    def _build_emission_matrix(self):
        """
        Build the full emission matrix from per-signal conditional distributions.

        Each signal has a 4×3 matrix: P(obs_level | state) for each state.
        The joint observation probability is the product (assuming conditional independence).
        """
        # Per-signal emission: P(observation_level | state)
        # Shape: (4 states, 3 levels) per signal

        # Speed Delta: HIGH state → likely FAST, LOW_HARVEST → likely SLOW
        self.emit_speed = np.array([
            [0.60, 0.30, 0.10],  # HIGH: usually fast
            [0.25, 0.55, 0.20],  # MEDIUM: usually normal
            [0.05, 0.25, 0.70],  # LOW_HARVEST: slow (charging)
            [0.05, 0.20, 0.75],  # LOW_DERATE: slow (no power)
        ])

        # Sector Delta: similar pattern to speed
        self.emit_sector = np.array([
            [0.55, 0.35, 0.10],  # HIGH: faster sectors
            [0.20, 0.60, 0.20],  # MEDIUM: same as baseline
            [0.05, 0.30, 0.65],  # LOW_HARVEST: slower sectors
            [0.05, 0.20, 0.75],  # LOW_DERATE: much slower
        ])

        # Throttle Pattern: HIGH → aggressive, LOW_HARVEST → lifting
        self.emit_throttle = np.array([
            [0.65, 0.25, 0.10],  # HIGH: aggressive throttle
            [0.20, 0.60, 0.20],  # MEDIUM: normal
            [0.10, 0.30, 0.60],  # LOW_HARVEST: lifting (saving)
            [0.05, 0.25, 0.70],  # LOW_DERATE: forced lifting
        ])

        # Gap Change: HIGH → closing gap, LOW → opening gap
        self.emit_gap = np.array([
            [0.55, 0.35, 0.10],  # HIGH: closing on others
            [0.25, 0.50, 0.25],  # MEDIUM: stable
            [0.10, 0.30, 0.60],  # LOW_HARVEST: falling back
            [0.10, 0.25, 0.65],  # LOW_DERATE: falling back
        ])

        # Straight Speed Variance: KEY SIGNAL for super-clipping detection
        # HIGH_VAR on straights = super-clipping (harvesting at full throttle)
        self.emit_straight_var = np.array([
            [0.60, 0.30, 0.10],  # HIGH: consistent speed (deploying smoothly)
            [0.40, 0.40, 0.20],  # MEDIUM: some variation
            [0.10, 0.25, 0.65],  # LOW_HARVEST: HIGH variance (super-clipping!)
            [0.15, 0.35, 0.50],  # LOW_DERATE: moderate-high variance (inconsistent)
        ])

        self._signal_emissions = [
            self.emit_speed,
            self.emit_sector,
            self.emit_throttle,
            self.emit_gap,
            self.emit_straight_var,
        ]

    def _observation_probability(self, state: int, obs: Observation) -> float:
        """
        P(observation | state) assuming conditional independence of signals.

        P(O | S) = P(speed|S) × P(sector|S) × P(throttle|S) × P(gap|S) × P(straight_var|S)
        """
        obs_vals = obs.as_tuple()
        prob = 1.0
        for signal_idx, obs_level in enumerate(obs_vals):
            prob *= self._signal_emissions[signal_idx][state, obs_level]
        return prob

    def update(self, observation: Observation) -> BeliefState:
        """
        Update belief state with new observation using the Forward algorithm.

        P(S_t | O_1...O_t) ∝ P(O_t | S_t) × Σ_s [P(S_t | S_{t-1}=s) × P(S_{t-1}=s | O_1...O_{t-1})]

        This is the core real-time inference step.
        """
        self._lap_count += 1
        self._obs_history.append(observation)

        # Forward step: predict + update
        # Predict: P(S_t | O_1...O_{t-1}) = Σ A[s_prev, s] × belief[s_prev]
        predicted = self.A.T @ self._belief

        # Update: P(S_t | O_1...O_t) ∝ P(O_t | S_t) × predicted
        emission_probs = np.array([
            self._observation_probability(s, observation)
            for s in range(self.N_STATES)
        ])

        updated = emission_probs * predicted

        # Normalize
        total = updated.sum()
        if total > 0:
            updated /= total
        else:
            updated = self.pi.copy()  # Fallback to prior

        self._belief = updated

        # Determine most likely state and confidence
        most_likely = ERSState(int(np.argmax(updated)))
        confidence = float(updated[most_likely])

        # Counter-harvest trap detection
        trap_risk = self._detect_counter_harvest_trap(observation)

        belief = BeliefState(
            probabilities=updated.copy(),
            most_likely=most_likely,
            confidence=confidence,
            counter_harvest_trap_risk=trap_risk,
            lap_number=self._lap_count,
        )

        self._history.append(belief)
        return belief

    def _detect_counter_harvest_trap(self, obs: Observation) -> float:
        """
        Detect the "counter-harvest trap" — when an opponent deliberately
        shows harvesting behavior to bait an attack, while actually having
        sufficient energy to defend.

        Indicators:
        1. P(LOW_HARVEST) is high (opponent appears to be charging)
        2. BUT gap is STABLE (not falling back as expected)
        3. AND straight speed variance is MEDIUM (not fully super-clipping)

        If these conditions hold, the opponent may be FAKING low energy.
        A naive driver would attack, wasting their own energy. A smart
        driver recognizes the trap and waits.

        Returns: Risk score 0.0 - 1.0
        """
        p_harvest = self._belief[ERSState.LOW_HARVEST]

        # Trap indicators
        appears_harvesting = p_harvest > 0.4
        gap_stable = obs.gap_change == ObsLevel.LEVEL_1  # STABLE gap
        not_fully_clipping = obs.straight_speed_var != ObsLevel.LEVEL_2  # Not HIGH variance

        # Check history for inconsistency (was HIGH recently, now "suddenly" LOW?)
        recent_high = False
        if len(self._history) >= 3:
            recent_beliefs = self._history[-3:]
            recent_high = any(b.p_high > 0.5 for b in recent_beliefs)

        # Score
        risk = 0.0
        if appears_harvesting and gap_stable:
            risk += 0.4
        if appears_harvesting and not_fully_clipping:
            risk += 0.3
        if recent_high and appears_harvesting:
            risk += 0.3  # Suspicious sudden change

        return min(1.0, risk)

    def viterbi(self, observations: list[Observation]) -> list[ERSState]:
        """
        Viterbi algorithm: find the most likely sequence of hidden states
        given a sequence of observations.

        Used for post-race analysis and validation.
        """
        T = len(observations)
        if T == 0:
            return []

        N = self.N_STATES

        # Viterbi trellis
        delta = np.zeros((T, N))
        psi = np.zeros((T, N), dtype=int)

        # Initialization
        for s in range(N):
            emit_p = self._observation_probability(s, observations[0])
            delta[0, s] = np.log(self.pi[s] + 1e-10) + np.log(emit_p + 1e-10)
            psi[0, s] = 0

        # Recursion
        for t in range(1, T):
            for s in range(N):
                emit_p = self._observation_probability(s, observations[t])
                trans_probs = delta[t - 1] + np.log(self.A[:, s] + 1e-10)
                best_prev = int(np.argmax(trans_probs))
                delta[t, s] = trans_probs[best_prev] + np.log(emit_p + 1e-10)
                psi[t, s] = best_prev

        # Backtrack
        path = np.zeros(T, dtype=int)
        path[T - 1] = int(np.argmax(delta[T - 1]))
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]

        return [ERSState(s) for s in path]

    def reset(self):
        """Reset to initial belief (new race/session)."""
        self._belief = self.pi.copy()
        self._history.clear()
        self._obs_history.clear()
        self._lap_count = 0

    @property
    def belief(self) -> BeliefState:
        """Current belief state."""
        if self._history:
            return self._history[-1]
        return BeliefState(probabilities=self.pi.copy())

    @property
    def history(self) -> list[BeliefState]:
        return self._history

    def get_accuracy(self, true_states: list[ERSState]) -> float:
        """
        Calculate inference accuracy against ground truth.
        Used for validation on synthetic data.
        """
        if not self._history or len(true_states) != len(self._history):
            return 0.0

        correct = sum(
            1 for belief, true in zip(self._history, true_states)
            if belief.most_likely == true
        )
        return correct / len(true_states)


# ============ HELPER: Telemetry → Observation Quantizer ============

class TelemetryQuantizer:
    """
    Converts raw telemetry values into quantized HMM observations.

    This bridges real FastF1 data with the HMM's discrete observation model.
    """

    def __init__(
        self,
        speed_thresholds: tuple = (-2.0, 2.0),    # km/h delta from expected
        sector_thresholds: tuple = (-0.3, 0.3),    # seconds delta
        gap_thresholds: tuple = (-0.1, 0.1),       # seconds change per lap
        var_thresholds: tuple = (5.0, 15.0),       # km/h variance on straights
    ):
        self.speed_th = speed_thresholds
        self.sector_th = sector_thresholds
        self.gap_th = gap_thresholds
        self.var_th = var_thresholds

    def quantize(
        self,
        speed_delta_kmh: float,
        sector_delta_s: float,
        throttle_aggression: float,  # 0-1 scale
        gap_change_s: float,
        straight_speed_variance_kmh: float,
    ) -> Observation:
        """Convert raw telemetry to quantized observation."""
        return Observation(
            speed_delta=self._quantize_value(speed_delta_kmh, self.speed_th, invert=True),
            sector_delta=self._quantize_value(sector_delta_s, self.sector_th, invert=True),
            throttle_pattern=self._quantize_throttle(throttle_aggression),
            gap_change=self._quantize_value(gap_change_s, self.gap_th, invert=True),
            straight_speed_var=self._quantize_value(straight_speed_variance_kmh, self.var_th, invert=False),
        )

    @staticmethod
    def _quantize_value(value: float, thresholds: tuple, invert: bool = False) -> ObsLevel:
        """Quantize a continuous value into 3 levels."""
        low, high = thresholds
        if value < low:
            level = ObsLevel.LEVEL_0 if not invert else ObsLevel.LEVEL_2
        elif value > high:
            level = ObsLevel.LEVEL_2 if not invert else ObsLevel.LEVEL_0
        else:
            level = ObsLevel.LEVEL_1
        return level

    @staticmethod
    def _quantize_throttle(aggression: float) -> ObsLevel:
        """Quantize throttle aggression (0-1) into 3 levels."""
        if aggression > 0.7:
            return ObsLevel.LEVEL_0  # AGGRESSIVE
        elif aggression > 0.3:
            return ObsLevel.LEVEL_1  # NORMAL
        return ObsLevel.LEVEL_2      # LIFTING
