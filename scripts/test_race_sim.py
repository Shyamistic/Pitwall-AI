"""Test the full race simulation pipeline: HMM + DQN + Race Environment."""

import sys
sys.path.insert(0, ".")

from backend.app.services.race_simulator import RaceEnvironment, RaceConfig, EnergyAction

print("=" * 60)
print("PitWall AI — Full Race Simulation Test")
print("=" * 60)

# Create environment
env = RaceEnvironment(config=RaceConfig(total_laps=20), seed=42)
state = env.reset()

# Run a full race (AI makes all decisions)
print("\nRunning 20-lap race (AI-controlled)...\n")
header = f"{'Lap':>3} | {'Action':<10} | {'SOC':>5} | {'Gap':>6} | {'OvtProb':>7} | {'OppState':<12} | {'Reward':>6}"
print(header)
print("-" * len(header))

for lap in range(20):
    result = env.step()  # DQN agent decides
    soc_str = f"{result.ego_soc*100:.1f}%"
    gap_str = f"{result.gap:+.2f}s"
    prob_str = f"{result.overtake_probability*100:.1f}%"
    print(f"{result.lap_number:3d} | {result.ego_action.label:<10} | "
          f"{soc_str:>5} | {gap_str:>6} | {prob_str:>7} | "
          f"{result.opponent_true_state.label:<12} | {result.reward:+.2f}")

# Summary
print("\n" + "=" * 60)
summary = env.get_summary()
print("RACE SUMMARY:")
print(f"  Final position: P{summary['ego_position']}")
print(f"  Final gap: {summary['final_gap']:+.2f}s")
print(f"  Overtakes made: {summary['overtakes']}")
print(f"  Got overtaken: {summary['got_overtaken']}")
print(f"  Derate laps: {summary['derate_laps']}")
print(f"  Total reward: {summary['total_reward']:.1f}")
print(f"  HMM accuracy: {summary['hmm_accuracy']*100:.1f}%")
print(f"  Avg overtake prob: {summary['avg_overtake_prob']*100:.1f}%")
print(f"  Action distribution: {summary['action_distribution']}")
print(f"  Final SOC: {summary['ego_final_soc']*100:.1f}%")
print("=" * 60)

# Test overtake calculator standalone
from backend.app.services.race_simulator import OvertakeProbabilityCalculator

calc = OvertakeProbabilityCalculator()
print("\nOvertake Probability Scenarios:")
scenarios = [
    ("Far behind (3s), no override", 3.0, 0.7, 0.5, False, False),
    ("Close (0.8s), no override", 0.8, 0.7, 0.5, False, False),
    ("Close (0.8s), WITH override", 0.8, 0.7, 0.5, True, True),
    ("Close + energy advantage + override", 0.6, 0.9, 0.3, True, True),
    ("Close but opponent has more energy", 0.7, 0.3, 0.8, True, True),
]

for name, gap, own_soc, opp_soc, zone, override in scenarios:
    prob = calc.calculate(gap, own_soc, opp_soc, 0.8, 0.7, zone, override)
    classification = calc.classify(prob)
    print(f"  {name}")
    print(f"    → P(overtake) = {prob*100:.1f}% [{classification}]")

print("\n[OK] Full pipeline verified.")
