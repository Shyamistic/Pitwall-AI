"""
Quick validation of the HMM engine on synthetic data.

Generates a synthetic race with known opponent states,
then tests if the HMM can infer those states correctly.
"""

import sys
import numpy as np
sys.path.insert(0, ".")

from backend.app.services.hmm_engine import (
    OpponentHMM, Observation, ObsLevel, ERSState, BeliefState, TelemetryQuantizer
)


def generate_synthetic_race(n_laps: int = 30, seed: int = 42) -> tuple:
    """
    Generate a synthetic race with known true states and noisy observations.
    
    Returns: (true_states, observations)
    """
    rng = np.random.default_rng(seed)
    
    # Ground truth state sequence (realistic energy cycling)
    true_states = []
    current = ERSState.HIGH
    
    for lap in range(n_laps):
        true_states.append(current)
        
        # Simulate realistic transitions
        r = rng.random()
        if current == ERSState.HIGH:
            if r < 0.3: current = ERSState.MEDIUM  # Depleting
        elif current == ERSState.MEDIUM:
            if r < 0.25: current = ERSState.LOW_HARVEST  # Need to charge
            elif r < 0.10: current = ERSState.HIGH  # Good harvest last lap
        elif current == ERSState.LOW_HARVEST:
            if r < 0.35: current = ERSState.MEDIUM  # Charged up
            elif r < 0.45: current = ERSState.HIGH  # Fully charged
        elif current == ERSState.LOW_DERATE:
            if r < 0.30: current = ERSState.LOW_HARVEST  # Start harvesting
    
    # Generate noisy observations based on true states
    observations = []
    for state in true_states:
        obs = _generate_observation_from_state(state, rng)
        observations.append(obs)
    
    return true_states, observations


def _generate_observation_from_state(state: ERSState, rng) -> Observation:
    """Generate a noisy observation given the true hidden state."""
    
    # State-specific observation distributions (noisy versions of truth)
    if state == ERSState.HIGH:
        speed = rng.choice([0, 0, 0, 1, 1, 2])  # Mostly FAST
        sector = rng.choice([0, 0, 1, 1, 2])
        throttle = rng.choice([0, 0, 0, 1])
        gap = rng.choice([0, 0, 1, 1, 2])
        straight_var = rng.choice([0, 0, 0, 1, 1])  # LOW variance
    elif state == ERSState.MEDIUM:
        speed = rng.choice([0, 1, 1, 1, 2])  # Mostly NORMAL
        sector = rng.choice([0, 1, 1, 1, 2])
        throttle = rng.choice([0, 1, 1, 1, 2])
        gap = rng.choice([0, 1, 1, 1, 2])
        straight_var = rng.choice([0, 1, 1, 1, 2])
    elif state == ERSState.LOW_HARVEST:
        speed = rng.choice([0, 1, 2, 2, 2])  # Mostly SLOW
        sector = rng.choice([1, 2, 2, 2])
        throttle = rng.choice([1, 2, 2, 2])
        gap = rng.choice([1, 2, 2, 2])  # OPENING
        straight_var = rng.choice([1, 2, 2, 2, 2])  # HIGH variance (super-clip!)
    else:  # LOW_DERATE
        speed = rng.choice([1, 2, 2, 2, 2])  # Very SLOW
        sector = rng.choice([2, 2, 2, 1])
        throttle = rng.choice([2, 2, 2, 1])
        gap = rng.choice([2, 2, 2, 1])
        straight_var = rng.choice([1, 2, 2, 1])
    
    return Observation(
        speed_delta=ObsLevel(speed),
        sector_delta=ObsLevel(sector),
        throttle_pattern=ObsLevel(throttle),
        gap_change=ObsLevel(gap),
        straight_speed_var=ObsLevel(straight_var),
    )


def main():
    print("=" * 60)
    print("PitWall AI — HMM Engine Validation")
    print("=" * 60)
    
    hmm = OpponentHMM()
    
    # Run multiple synthetic races to get average accuracy
    accuracies = []
    trap_detections = 0
    total_traps = 0
    
    for seed in range(50):
        hmm.reset()
        true_states, observations = generate_synthetic_race(n_laps=30, seed=seed)
        
        # Run Forward algorithm (real-time inference)
        for obs in observations:
            hmm.update(obs)
        
        # Calculate accuracy
        accuracy = hmm.get_accuracy(true_states)
        accuracies.append(accuracy)
        
        # Check counter-harvest trap detection
        for i, (state, belief) in enumerate(zip(true_states, hmm.history)):
            # A "trap" is when opponent was recently HIGH and now shows LOW_HARVEST
            if i >= 2 and true_states[i] == ERSState.HIGH and \
               any(b.most_likely == ERSState.LOW_HARVEST for b in hmm.history[max(0,i-2):i]):
                total_traps += 1
                if belief.counter_harvest_trap_risk > 0.3:
                    trap_detections += 1
    
    # Also test Viterbi on one race
    hmm.reset()
    true_states, observations = generate_synthetic_race(n_laps=30, seed=99)
    viterbi_path = hmm.viterbi(observations)
    viterbi_accuracy = sum(1 for t, v in zip(true_states, viterbi_path) if t == v) / len(true_states)
    
    # Results
    avg_accuracy = np.mean(accuracies)
    print(f"\n  Forward Algorithm (real-time) accuracy:")
    print(f"    Mean: {avg_accuracy*100:.1f}%")
    print(f"    Min:  {min(accuracies)*100:.1f}%")
    print(f"    Max:  {max(accuracies)*100:.1f}%")
    print(f"    Std:  {np.std(accuracies)*100:.1f}%")
    
    print(f"\n  Viterbi (offline) accuracy: {viterbi_accuracy*100:.1f}%")
    
    if total_traps > 0:
        trap_recall = trap_detections / total_traps
        print(f"\n  Counter-Harvest Trap Detection:")
        print(f"    Total trap situations: {total_traps}")
        print(f"    Detected: {trap_detections}")
        print(f"    Recall: {trap_recall*100:.1f}%")
    else:
        print(f"\n  No trap situations in test data.")
    
    # Target: >85% accuracy (matches paper's 92.3% claim)
    print(f"\n{'=' * 60}")
    if avg_accuracy >= 0.85:
        print(f"  [PASS] HMM accuracy {avg_accuracy*100:.1f}% >= 85% target")
    elif avg_accuracy >= 0.70:
        print(f"  [OK] HMM accuracy {avg_accuracy*100:.1f}% >= 70% minimum viable")
    else:
        print(f"  [WARN] HMM accuracy {avg_accuracy*100:.1f}% below 70% — tune matrices")
    print(f"{'=' * 60}")
    
    # Show sample belief evolution
    print(f"\n  Sample belief evolution (last race, first 10 laps):")
    hmm.reset()
    true_states, observations = generate_synthetic_race(n_laps=10, seed=42)
    for i, obs in enumerate(observations):
        belief = hmm.update(obs)
        true_label = true_states[i].label
        pred_label = belief.most_likely.label
        match = "✓" if true_states[i] == belief.most_likely else "✗"
        print(f"    Lap {i+1:2d}: True={true_label:12s} | Predicted={pred_label:12s} "
              f"| Conf={belief.confidence:.2f} | TrapRisk={belief.counter_harvest_trap_risk:.2f} {match}")


if __name__ == "__main__":
    main()
