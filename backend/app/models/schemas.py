"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


# --- Enums ---

class SeverityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DefectType(str, Enum):
    POTHOLE = "pothole"
    CRACK_LONGITUDINAL = "crack_longitudinal"
    CRACK_TRANSVERSE = "crack_transverse"
    CRACK_ALLIGATOR = "crack_alligator"
    DEBRIS = "debris"
    SPEED_BUMP = "speed_bump"
    ROUGH_SURFACE = "rough_surface"


class TyrePosition(str, Enum):
    FRONT_LEFT = "front_left"
    FRONT_RIGHT = "front_right"
    REAR_LEFT = "rear_left"
    REAR_RIGHT = "rear_right"


class AlertType(str, Enum):
    ROAD_DEFECT = "road_defect"
    TYRE_WARNING = "tyre_warning"
    TYRE_CRITICAL = "tyre_critical"


# --- Request Schemas ---

class VibrationData(BaseModel):
    """Incoming vibration sensor data from ESP32."""
    timestamp: int
    vibration_raw: int = Field(..., ge=0, le=4095, description="12-bit ADC value")
    vibration_rms: float = Field(..., ge=0.0, le=5.0)
    gps_lat: Optional[float] = 30.7128
    gps_lon: Optional[float] = 76.6944


# --- Response Schemas ---

class Detection(BaseModel):
    """A single road defect detection."""
    class_id: int
    label: DefectType
    confidence: float = Field(..., ge=0.0, le=1.0)
    severity: SeverityLevel
    bbox: list[float] = Field(..., description="[x1, y1, x2, y2] normalized")
    area_fraction: float = Field(..., ge=0.0, le=1.0)


class RoadQualityReport(BaseModel):
    """Road quality assessment for a frame/segment."""
    rqi_score: float = Field(..., ge=0.0, le=100.0)
    detections: list[Detection]
    frame_timestamp: int
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None


class TyreHealthStatus(BaseModel):
    """Health status for a single tyre."""
    position: TyrePosition
    remaining_useful_life_km: float
    confidence_interval: list[float] = Field(..., min_length=2, max_length=2)
    degradation_rate_mm_per_km: float
    risk_level: SeverityLevel
    road_quality_impact_factor: float = Field(
        ..., description="Multiplier vs baseline: 1.0 = normal, >1 = faster wear"
    )
    tread_depth_mm: float


class VehicleStatus(BaseModel):
    """Complete status for a fleet vehicle."""
    vehicle_id: str
    gps_lat: float
    gps_lon: float
    speed_kmh: float
    tyres: list[TyreHealthStatus]
    current_rqi: float
    cumulative_distance_km: float
    alerts: list["Alert"] = []


class Alert(BaseModel):
    """System alert for dashboard."""
    alert_type: AlertType
    severity: SeverityLevel
    message: str
    vehicle_id: Optional[str] = None
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    timestamp: int


class F1ComparisonData(BaseModel):
    """Data for F1 vs Fleet comparison panel."""
    f1_race_name: str
    f1_driver: str
    f1_compound: str
    f1_laps: list[int]
    f1_degradation: list[float]  # Lap time delta from fresh tyre
    fleet_vehicle_id: str
    fleet_km: list[float]
    fleet_degradation: list[float]  # Tread depth reduction
    similarity_score: float = Field(..., ge=0.0, le=1.0)


# Update forward reference
VehicleStatus.model_rebuild()
