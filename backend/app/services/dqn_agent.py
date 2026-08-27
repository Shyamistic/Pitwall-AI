"""
PitWall AI — Deep Q-Network Agent for Energy Deployment Policy

Selects the optimal energy action (DEPLOY / HARVEST / HOLD / OVERRIDE)
given the current race state and HMM-inferred opponent belief state.

Architecture:
    Input (12-dim state) → Dense(64, ReLU) → Dense(64, ReLU) → Dense(4, Linear)
    Total parameters: ~5,000 (runs anywhere in <10ms)

Actions:
    0: DEPLOY   — Maximum electrical power output, fast SOC drain
    1: HARVEST  — Regenerative braking / super-clip, SOC charges, speed sacrifice
    2: HOLD     — Balanced mode, maintain SOC, neutral speed
    3: OVERRIDE — Boost mode (only available when gap < 1s), massive deploy

Training:
    - Epsilon-greedy exploration
    - Experience replay buffer (50K transitions)
    - Target network (soft update every 500 steps)
    - Reward: lap time gain + energy conservation + overtake success - penalties

References:
    - arxiv 2603.01290 (HMM-POMDP for F1 2026 Energy Strategy)
    - arxiv 2602.23056 (Learning-based Multi-agent Race Strategies)
"""

import numpy as np
from enum import IntEnum
from dataclasses import dataclass
from collections import deque
from typing import Optional
import random

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ============ ENUMS ============

class EnergyAction(IntEnum):
    """Discrete energy deployment actions."""
    DEPLOY = 0    # Max power output (drains SOC fast, fast on track)
    HARVEST = 1   # Charge battery (slow on track, builds SOC)
    HOLD = 2      # Balanced (neutral SOC change, normal speed)
    OVERRIDE = 3  # Boost mode (only if gap < 1s, drains SOC very fast)

    @property
    def label(self) -> str:
        return ["DEPLOY", "HARVEST", "HOLD", "OVERRIDE"][self.value]

    @property
    def emoji(self) -> str:
        return ["⚡", "🔋", "⏸️", "🚀"][self.value]


# ============ DATA CLASSES ============

@dataclass
class RaceState:
    """
    12-dimensional state vector for the DQN.

    Encodes everything the agent needs to make an energy decision.
    """
    own_soc: float              # 0-1, own battery state of charge
    opp_p_high: float           # HMM belief: P(opponent HIGH)
    opp_p_medium: float         # HMM belief: P(opponent MEDIUM)
    opp_p_low_harvest: float    # HMM belief: P(opponent LOW_HARVEST)
    opp_p_low_derate: float     # HMM belief: P(opponent LOW_DERATE)
    gap_ahead: float            # Seconds to car ahead (0-5, normalized)
    gap_behind: float           # Seconds to car behind (0-5, normalized)
    lap_fraction: float         # 0-1, position within current lap
    lap_progress: float         # 0-1, race completion (lap_num / total_laps)
    tyre_condition: float       # 0-1, tyre grip remaining
    is_overtake_zone: float     # 0 or 1, currently in DRS/Override zone
    can_override: float         # 0 or 1, gap < 1 second to car ahead

    def to_tensor(self) -> "torch.Tensor":
        """Convert to PyTorch tensor for DQN input."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not installed")
        return torch.FloatTensor([
            self.own_soc,
            self.opp_p_high,
            self.opp_p_medium,
            self.opp_p_low_harvest,
            self.opp_p_low_derate,
            self.gap_ahead / 5.0,       # Normalize to ~0-1
            self.gap_behind / 5.0,
            self.lap_fraction,
            self.lap_progress,
            self.tyre_condition,
            self.is_overtake_zone,
            self.can_override,
        ])

    def to_numpy(self) -> np.ndarray:
        """Convert to numpy array."""
        return np.array([
            self.own_soc,
            self.opp_p_high,
            self.opp_p_medium,
            self.opp_p_low_harvest,
            self.opp_p_low_derate,
            self.gap_ahead / 5.0,
            self.gap_behind / 5.0,
            self.lap_fraction,
            self.lap_progress,
            self.tyre_condition,
            self.is_overtake_zone,
            self.can_override,
        ], dtype=np.float32)


@dataclass
class ActionResult:
    """Result of taking an action in the environment."""
    action: EnergyAction
    reward: float
    new_soc: float
    lap_time_delta: float   # Positive = faster, negative = slower
    overtake_occurred: bool
    got_overtaken: bool
    derate_occurred: bool   # Ran out of energy


# ============ DQN NETWORK (PyTorch) ============

if TORCH_AVAILABLE:
    class QNetwork(nn.Module):
        """
        Lightweight Q-Network for energy policy.

        Architecture: 12 → 64 → 64 → 4
        ~5,000 parameters. Inference: <1ms on CPU.
        """

        def __init__(self, state_dim: int = 12, action_dim: int = 4, hidden: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, action_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


# ============ REPLAY BUFFER ============

class ReplayBuffer:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity: int = 50000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> tuple:
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ============ DQN AGENT ============

class EnergyDQNAgent:
    """
    Deep Q-Network agent for energy deployment decisions.

    Supports:
    - Training mode (epsilon-greedy exploration + replay buffer + target network)
    - Inference mode (greedy action selection from pre-trained weights)
    - Rule-based fallback (if PyTorch unavailable)
    """

    def __init__(
        self,
        state_dim: int = 12,
        action_dim: int = 4,
        hidden_dim: int = 64,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 5000,
        target_update_freq: int = 500,
        buffer_capacity: int = 50000,
        batch_size: int = 64,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.batch_size = batch_size
        self.steps_done = 0
        self.training_enabled = TORCH_AVAILABLE

        if TORCH_AVAILABLE:
            self.device = torch.device("cpu")  # Laptop inference
            self.policy_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
            self.target_net = QNetwork(state_dim, action_dim, hidden_dim).to(self.device)
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.target_net.eval()
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
            self.replay_buffer = ReplayBuffer(buffer_capacity)
        else:
            self.policy_net = None
            self.target_net = None
            self.replay_buffer = None

    def select_action(self, state: RaceState, training: bool = False) -> EnergyAction:
        """
        Select an energy deployment action.

        In training mode: epsilon-greedy exploration.
        In inference mode: greedy (best Q-value) OR rule-based fallback.
        """
        # Enforce Override Mode rules
        if state.can_override == 0 and state.own_soc > 0.3:
            # Can't override without being within 1 second
            valid_actions = [EnergyAction.DEPLOY, EnergyAction.HARVEST, EnergyAction.HOLD]
        elif state.own_soc < 0.05:
            # No energy left — must harvest
            return EnergyAction.HARVEST
        else:
            valid_actions = list(EnergyAction)

        if self.training_enabled and self.policy_net is not None:
            return self._select_dqn_action(state, training, valid_actions)
        else:
            return self._select_rule_based(state)

    def _select_dqn_action(
        self, state: RaceState, training: bool, valid_actions: list
    ) -> EnergyAction:
        """DQN-based action selection with epsilon-greedy."""
        self.steps_done += 1

        # Epsilon-greedy exploration during training
        if training:
            eps_threshold = self.epsilon_end + (self.epsilon - self.epsilon_end) * \
                np.exp(-self.steps_done / self.epsilon_decay)

            if random.random() < eps_threshold:
                return random.choice(valid_actions)

        # Greedy: pick action with highest Q-value
        with torch.no_grad():
            state_tensor = state.to_tensor().unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).squeeze()

            # Mask invalid actions with -inf
            for a in EnergyAction:
                if a not in valid_actions:
                    q_values[a.value] = float('-inf')

            best_action = int(q_values.argmax().item())
            return EnergyAction(best_action)

    def _select_rule_based(self, state: RaceState) -> EnergyAction:
        """
        Rule-based fallback policy (no PyTorch needed).

        Implements sensible heuristics matching F1 2026 strategy:
        - Override when close and have energy
        - Deploy on straights/overtake zones with sufficient SOC
        - Harvest when SOC low and not in attack position
        - Hold otherwise
        """
        # Priority 1: Override Mode (boost when within 1 second)
        if state.can_override and state.own_soc > 0.3:
            # Check if opponent is likely vulnerable (not HIGH energy)
            if state.opp_p_low_derate > 0.3 or state.opp_p_low_harvest > 0.3:
                return EnergyAction.OVERRIDE

        # Priority 2: Must harvest (critically low)
        if state.own_soc < 0.15:
            return EnergyAction.HARVEST

        # Priority 3: Deploy in overtake zones with good energy
        if state.is_overtake_zone and state.own_soc > 0.4:
            return EnergyAction.DEPLOY

        # Priority 4: Harvest when safe (big gap behind, not attacking)
        if state.gap_behind > 2.0 and state.own_soc < 0.5:
            return EnergyAction.HARVEST

        # Priority 5: Deploy if opponent is weak and we have energy
        if state.opp_p_low_derate > 0.4 and state.own_soc > 0.5:
            return EnergyAction.DEPLOY

        # Priority 6: Late race deploy (burn remaining energy)
        if state.lap_progress > 0.85 and state.own_soc > 0.3:
            return EnergyAction.DEPLOY

        # Default: Hold
        return EnergyAction.HOLD

    def train_step(self) -> Optional[float]:
        """
        Perform one training step (sample batch, compute loss, backprop).

        Returns loss value or None if buffer too small.
        """
        if not self.training_enabled or self.replay_buffer is None:
            return None
        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Current Q-values
        q_values = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze()

        # Target Q-values (Double DQN: use policy net to select action, target net to evaluate)
        with torch.no_grad():
            next_actions = self.policy_net(next_states_t).argmax(dim=1)
            next_q_values = self.target_net(next_states_t).gather(1, next_actions.unsqueeze(1)).squeeze()
            targets = rewards_t + self.gamma * next_q_values * (1 - dones_t)

        # Loss and backprop
        loss = nn.functional.mse_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Update target network periodically
        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()

    def store_transition(self, state: RaceState, action: EnergyAction,
                         reward: float, next_state: RaceState, done: bool):
        """Store a transition in the replay buffer."""
        if self.replay_buffer is not None:
            self.replay_buffer.push(
                state.to_numpy(), action.value, reward,
                next_state.to_numpy(), done
            )

    def save(self, path: str):
        """Save trained model weights."""
        if self.training_enabled and self.policy_net is not None:
            torch.save(self.policy_net.state_dict(), path)

    def load(self, path: str):
        """Load pre-trained model weights."""
        if self.training_enabled and self.policy_net is not None:
            self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
            self.policy_net.eval()

    def get_q_values(self, state: RaceState) -> dict:
        """Get Q-values for all actions (for visualization)."""
        if self.training_enabled and self.policy_net is not None:
            with torch.no_grad():
                state_tensor = state.to_tensor().unsqueeze(0).to(self.device)
                q_vals = self.policy_net(state_tensor).squeeze().numpy()
                return {
                    EnergyAction(i).label: float(q_vals[i])
                    for i in range(self.action_dim)
                }
        else:
            # Rule-based: return heuristic scores
            action = self._select_rule_based(state)
            scores = {a.label: 0.0 for a in EnergyAction}
            scores[action.label] = 1.0
            return scores


# ============ REWARD FUNCTION ============

def compute_reward(
    action: EnergyAction,
    state: RaceState,
    lap_time_delta: float,
    overtake_success: bool,
    overtake_failure: bool,
    got_overtaken: bool,
    derate_occurred: bool,
    new_soc: float,
) -> float:
    """
    Compute the reward for a state-action transition.

    Balances multiple objectives:
    - Lap time improvement (primary performance metric)
    - Successful overtakes (major positive reward)
    - Energy conservation (avoid derate)
    - Position defense (don't get overtaken)

    Returns: scalar reward value
    """
    reward = 0.0

    # Lap time improvement (normalized: 0.5s faster = +1.0)
    reward += lap_time_delta * 2.0

    # Overtake outcomes
    if overtake_success:
        reward += 5.0  # Major reward for position gain
    if overtake_failure:
        reward -= 3.0  # Penalty for wasted attack (energy spent, no gain)
    if got_overtaken:
        reward -= 2.0  # Penalty for losing position

    # Energy management
    if derate_occurred:
        reward -= 4.0  # Severe penalty for running out of energy

    # Conservation bonus (maintaining healthy SOC)
    if new_soc > 0.3:
        reward += 0.3  # Small bonus for not being critically low

    # Override bonus (using it when available is usually good)
    if action == EnergyAction.OVERRIDE and overtake_success:
        reward += 2.0  # Extra reward for good Override usage

    # Harvest when safe (good long-term thinking)
    if action == EnergyAction.HARVEST and state.gap_behind > 2.0:
        reward += 0.5  # Reward harvesting when it's safe to do so

    # Punish harvesting when being attacked
    if action == EnergyAction.HARVEST and state.gap_behind < 1.0:
        reward -= 1.5  # Bad idea to harvest when someone is behind you

    return reward
