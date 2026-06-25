"""
Shared Pydantic models for the GrowGuard cloud layer.

These models cross the boundary between Kafka consumer, Qwen-Max client,
database persistence, and SMS notification.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Inbound from edge nodes
# ---------------------------------------------------------------------------

class AnomalyEvent(BaseModel):
    """
    Deserialized form of a message from the growguard-anomalies Kafka topic.
    Matches the payload published by edge/agent.py.
    """
    node_id: str
    bay_id: str
    timestamp: float
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    disease_name: Optional[str] = None
    affected_parts: list[str] = Field(default_factory=list)
    severity: int = Field(..., ge=0, le=10)
    # Environmental readings at time of capture
    temperature_c: float
    humidity_pct: float
    co2_ppm: float
    pressure_hpa: float
    soil_moisture_pct: float
    # Base64-encoded JPEG
    image_b64: str


# ---------------------------------------------------------------------------
# Sensor time series (assembled from RDS for the prompt)
# ---------------------------------------------------------------------------

class SensorDataPoint(BaseModel):
    """Single sensor reading in the time series."""
    timestamp: float
    temperature_c: float
    humidity_pct: float
    co2_ppm: float
    pressure_hpa: float
    soil_moisture_pct: float


class SensorTimeSeries(BaseModel):
    """24-hour sensor history for one bay."""
    bay_id: str
    node_id: str
    readings: list[SensorDataPoint] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Assembled context for Qwen-Max prompt
# ---------------------------------------------------------------------------

class NeighborSnapshot(BaseModel):
    """Summary of a neighbouring bay's sensor state."""
    bay_id: str
    node_id: str
    recent_readings: list[SensorDataPoint] = Field(default_factory=list)
    recent_anomalies: list[str] = Field(default_factory=list, description="Brief text descriptions")


class PriorAnomaly(BaseModel):
    """Historical anomaly record for the same bay this growth cycle."""
    timestamp: float
    label: str
    disease_name: Optional[str]
    severity: int
    summary: str


class CloudContext(BaseModel):
    """Full context assembled by the cloud worker before calling Qwen-Max."""
    event: AnomalyEvent
    crop_variety: str
    growth_stage: str
    day_of_cycle: int
    time_series: SensorTimeSeries
    neighbor_data: list[NeighborSnapshot] = Field(default_factory=list)
    anomaly_log: list[PriorAnomaly] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Qwen-Max output
# ---------------------------------------------------------------------------

class RemediationStep(BaseModel):
    """A single actionable step in the remediation plan."""
    priority: int = Field(..., ge=1, le=5, description="1=immediate, 5=optional")
    action: str
    rationale: str
    expected_outcome: str
    time_to_act_hours: float


class SpreadRisk(BaseModel):
    """Assessment of disease propagation risk to adjacent bays."""
    at_risk_bays: list[str]
    risk_level: str  # low | medium | high
    reasoning: str


class RemediationPlan(BaseModel):
    """
    Structured output from Qwen-Max pathology analysis.
    Returned as JSON and validated before storage.
    """
    bay_id: str
    timestamp: float
    diagnosis: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    causal_reasoning: str
    spread_risk: SpreadRisk
    steps: list[RemediationStep]
    follow_up_interval_hours: float
    alert_human: bool
    summary_one_line: str


# ---------------------------------------------------------------------------
# Notification
# ---------------------------------------------------------------------------

class SMSPayload(BaseModel):
    """Payload for Alibaba Cloud SMS alert."""
    phone_number: str
    bay_id: str
    diagnosis: str
    severity: int
    top_action: str
    dashboard_url: str
