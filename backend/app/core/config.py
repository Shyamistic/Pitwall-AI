"""PitWall AI — Application configuration."""

from pydantic import BaseModel
from pathlib import Path


class Settings(BaseModel):
    """Global application settings."""

    # App
    app_name: str = "PitWall AI"
    app_version: str = "0.1.0"
    debug: bool = True

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # Race Simulation
    default_laps: int = 30
    default_speed: float = 1.0  # 1x real-time
    default_seed: int = 42

    # DQN Model
    dqn_model_path: str = "ml/weights/dqn_energy_policy.pt"

    # F1 Data
    f1_cache_dir: str = "data/f1_cache"

    # Hardware
    esp32_expected: bool = True

    # Paths
    base_dir: Path = Path(__file__).resolve().parent.parent.parent


settings = Settings()
