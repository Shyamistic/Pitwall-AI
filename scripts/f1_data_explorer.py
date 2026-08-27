"""
Explore and visualize F1 tyre degradation data using FastF1.

This script pulls real F1 telemetry and generates comparison visualizations
for the hackathon demo.

Usage:
    python scripts/f1_data_explorer.py
"""

import fastf1
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path


# Enable cache
CACHE_DIR = Path("data/f1_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(str(CACHE_DIR))


def get_tyre_degradation(year: int, gp: str, driver: str = "VER") -> pd.DataFrame:
    """Extract tyre degradation data from a race session."""
    print(f"Loading {year} {gp} race data...")
    session = fastf1.get_session(year, gp, "R")
    session.load()

    laps = session.laps.pick_drivers(driver)
    laps = laps[laps["LapTime"].notna()]

    # Add stint info
    laps["LapTimeSec"] = laps["LapTime"].dt.total_seconds()
    laps["StintLap"] = laps.groupby("Stint").cumcount() + 1

    return laps[["LapNumber", "Stint", "StintLap", "Compound", "LapTimeSec", "TyreLife"]].reset_index(drop=True)


def plot_comparison(f1_data: pd.DataFrame, gp_name: str, driver: str):
    """Create side-by-side comparison plot: F1 vs Fleet degradation."""

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            f"F1: {driver} at {gp_name} — Tyre Degradation",
            "Fleet Vehicle VH-003 — Tyre Degradation (Road-Aware)"
        ],
        horizontal_spacing=0.08,
    )

    # F1 data — plot each stint
    colors = {"SOFT": "red", "MEDIUM": "gold", "HARD": "white", "INTERMEDIATE": "green", "WET": "blue"}

    for stint_num, stint_data in f1_data.groupby("Stint"):
        compound = stint_data.iloc[0]["Compound"]
        color = colors.get(compound, "gray")

        # Calculate degradation (delta from best lap in stint)
        best_time = stint_data["LapTimeSec"].quantile(0.1)
        deg = stint_data["LapTimeSec"] - best_time

        fig.add_trace(
            go.Scatter(
                x=stint_data["StintLap"],
                y=deg,
                mode="lines+markers",
                name=f"Stint {stint_num} ({compound})",
                line=dict(color=color),
                marker=dict(size=4),
            ),
            row=1, col=1,
        )

    # Fleet data — simulated with road quality impact
    km_points = np.linspace(0, 50000, 100)

    # Good road scenario
    good_road_wear = 0.00015 * 1.3 * km_points  # RQI=85
    fig.add_trace(
        go.Scatter(
            x=km_points / 1000,
            y=8.0 - good_road_wear,
            mode="lines",
            name="Good Roads (RQI=85)",
            line=dict(color="green", width=2),
        ),
        row=1, col=2,
    )

    # Bad road scenario
    bad_road_wear = 0.00015 * 2.2 * km_points  # RQI=40
    fig.add_trace(
        go.Scatter(
            x=km_points / 1000,
            y=8.0 - bad_road_wear,
            mode="lines",
            name="Poor Roads (RQI=40)",
            line=dict(color="red", width=2),
        ),
        row=1, col=2,
    )

    # Minimum legal tread
    fig.add_hline(y=1.6, line_dash="dash", line_color="red",
                  annotation_text="Legal minimum (1.6mm)",
                  row=1, col=2)

    fig.update_xaxes(title_text="Stint Lap", row=1, col=1)
    fig.update_xaxes(title_text="Distance (x1000 km)", row=1, col=2)
    fig.update_yaxes(title_text="Lap Time Degradation (sec)", row=1, col=1)
    fig.update_yaxes(title_text="Tread Depth (mm)", row=1, col=2)

    fig.update_layout(
        title=dict(text="TrackShift 2026: F1 Tyre Intelligence → Fleet Predictive Maintenance"),
        template="plotly_dark",
        height=500,
        width=1200,
        showlegend=True,
    )

    # Save
    output_path = Path("docs/images/f1_vs_fleet_comparison.html")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path))
    print(f"Comparison plot saved to: {output_path}")

    return fig


def main():
    print("=" * 60)
    print("ApexFleet AI — F1 Data Explorer")
    print("=" * 60)

    # Try to load real data; fall back to synthetic if no internet
    try:
        f1_data = get_tyre_degradation(2024, "Monza", "VER")
        print(f"\nLoaded {len(f1_data)} laps for VER at 2024 Monza")
        print(f"Compounds used: {f1_data['Compound'].unique()}")
        print(f"Stints: {f1_data['Stint'].nunique()}")

        plot_comparison(f1_data, "2024 Monza", "VER")

    except Exception as e:
        print(f"\nFastF1 data load failed: {e}")
        print("Generating synthetic F1 data for offline development...")

        # Synthetic fallback
        laps = list(range(1, 30))
        synthetic = pd.DataFrame({
            "LapNumber": laps + laps[:20],
            "Stint": [1] * 29 + [2] * 20,
            "StintLap": laps + list(range(1, 21)),
            "Compound": ["MEDIUM"] * 29 + ["HARD"] * 20,
            "LapTimeSec": [80.5 + 0.04 * l**1.2 + np.random.normal(0, 0.08) for l in laps]
                        + [80.8 + 0.025 * l**1.1 + np.random.normal(0, 0.06) for l in range(1, 21)],
            "TyreLife": laps + list(range(1, 21)),
        })

        plot_comparison(synthetic, "2024 Monza (Synthetic)", "VER")

    print("\nDone! Open docs/images/f1_vs_fleet_comparison.html in browser.")


if __name__ == "__main__":
    main()
