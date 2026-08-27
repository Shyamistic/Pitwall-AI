"""
Generate synthetic fleet telemetry data for training the tyre degradation model.

This script creates realistic training data by simulating vehicles operating
on roads of varying quality (using Archard's Wear Law physics).

Output: CSV file with features and tyre wear labels for XGBoost training.
"""

import numpy as np
import pandas as pd
from pathlib import Path


# Constants (Archard's Wear Law parameters)
BASELINE_TREAD_DEPTH_MM = 8.0
MIN_TREAD_DEPTH_MM = 1.6
BASELINE_WEAR_COEFFICIENT = 0.00015  # mm per km on perfect road


def generate_vehicle_history(
    vehicle_id: str,
    total_km: float = 50000.0,
    sample_interval_km: float = 100.0,
    base_rqi: float = 70.0,
    rqi_variance: float = 15.0,
) -> pd.DataFrame:
    """
    Simulate a single vehicle's lifetime tyre wear history.

    Args:
        vehicle_id: Unique vehicle ID
        total_km: Total distance to simulate
        sample_interval_km: Distance between measurements
        base_rqi: Average road quality (0-100)
        rqi_variance: Variation in road quality

    Returns:
        DataFrame with features and tread_depth_mm target
    """
    n_samples = int(total_km / sample_interval_km)
    records = []

    cumulative_km = 0.0
    current_tread = BASELINE_TREAD_DEPTH_MM

    for i in range(n_samples):
        cumulative_km += sample_interval_km

        # Simulate varying road quality
        rqi = np.clip(
            base_rqi + np.random.normal(0, rqi_variance) + np.sin(i * 0.1) * 10,
            0, 100
        )

        # Simulate conditions
        speed = np.clip(np.random.normal(35, 12), 10, 80)
        load = np.clip(np.random.normal(500, 150), 200, 1200)
        temperature = np.clip(np.random.normal(32, 8), 5, 48)
        pressure = np.clip(np.random.normal(32, 3), 24, 38)
        potholes_per_km = max(0, (100 - rqi) / 20 + np.random.exponential(0.5))
        hard_braking = max(0, np.random.exponential(0.15))
        sharp_turns = max(0, np.random.exponential(0.08))
        tyre_age_days = int(cumulative_km / 150)  # ~150 km/day average

        # Physics-based wear calculation
        road_impact = 1.0 + (100.0 - rqi) * 0.02
        pothole_impact = 1.0 + potholes_per_km * 0.15
        temp_factor = 1.0 + max(0, temperature - 25) * 0.01
        load_factor = load / 400.0
        pressure_factor = 1.0 + max(0, 30 - pressure) * 0.05
        braking_factor = 1.0 + hard_braking * 0.3
        speed_factor = 1.0 + max(0, speed - 40) * 0.005

        effective_wear = (
            BASELINE_WEAR_COEFFICIENT
            * road_impact
            * pothole_impact
            * temp_factor
            * load_factor
            * pressure_factor
            * braking_factor
            * speed_factor
            * sample_interval_km
        )

        # Add noise
        effective_wear *= np.random.uniform(0.9, 1.1)

        current_tread = max(MIN_TREAD_DEPTH_MM, current_tread - effective_wear)

        records.append({
            "vehicle_id": vehicle_id,
            "cumulative_distance_km": cumulative_km,
            "avg_road_quality_index": rqi,
            "road_quality_variance": rqi_variance,
            "pothole_count_per_km": potholes_per_km,
            "avg_speed_kmh": speed,
            "avg_load_kg": load,
            "ambient_temperature_c": temperature,
            "tyre_pressure_psi": pressure,
            "tyre_age_days": tyre_age_days,
            "hard_braking_events_per_km": hard_braking,
            "sharp_turn_events_per_km": sharp_turns,
            # Targets
            "tread_depth_mm": current_tread,
            "remaining_useful_life_km": max(0, (current_tread - MIN_TREAD_DEPTH_MM) / BASELINE_WEAR_COEFFICIENT / road_impact),
        })

    return pd.DataFrame(records)


def main():
    """Generate full synthetic dataset."""
    output_dir = Path("data/synthetic_fleet")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic fleet telemetry data...")
    print("=" * 60)

    all_data = []

    # Simulate diverse vehicles on different road conditions
    scenarios = [
        # (vehicle_id, total_km, base_rqi, rqi_variance)  — representing different routes
        ("VH-001", 60000, 75, 10),    # Good urban roads
        ("VH-002", 45000, 55, 20),    # Mixed suburban
        ("VH-003", 55000, 40, 25),    # Poor rural roads
        ("VH-004", 35000, 85, 8),     # Highway mostly
        ("VH-005", 50000, 60, 18),    # Industrial area
        ("VH-006", 40000, 45, 22),    # Construction zones
        ("VH-007", 65000, 70, 12),    # Tier-2 city roads
        ("VH-008", 30000, 90, 5),     # Premium expressway
        ("VH-009", 55000, 50, 20),    # Old city narrow lanes
        ("VH-010", 48000, 65, 15),    # Suburban mixed
    ]

    for vid, km, rqi, var in scenarios:
        print(f"  Generating {vid}: {km}km, RQI={rqi}±{var}")
        df = generate_vehicle_history(vid, km, 100.0, rqi, var)
        all_data.append(df)

    # Combine all vehicles
    full_dataset = pd.concat(all_data, ignore_index=True)

    # Save
    output_path = output_dir / "fleet_tyre_data.csv"
    full_dataset.to_csv(output_path, index=False)

    print(f"\n{'=' * 60}")
    print(f"Dataset generated: {output_path}")
    print(f"Total samples: {len(full_dataset)}")
    print(f"Vehicles: {full_dataset['vehicle_id'].nunique()}")
    print(f"\nFeature columns: {list(full_dataset.columns)}")
    print(f"\nDataset stats:")
    print(full_dataset.describe().round(2))


if __name__ == "__main__":
    main()
