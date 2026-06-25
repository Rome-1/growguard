"""
Prompt construction and response parsing for the Qwen-Max cloud analysis step.

build_prompt() assembles the multimodal message list expected by the DashScope
MultiModalConversation API. parse_response() extracts and validates the JSON
body. format_time_series() renders sensor history in a compact human-readable
table for the prompt.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

import structlog
from pydantic import ValidationError

from schema import CloudContext, RemediationPlan, SensorTimeSeries

logger = structlog.get_logger(__name__)

# Schema description injected into the prompt so the model returns a
# conformant payload on the first try.
_RESPONSE_SCHEMA_HINT = json.dumps(
    {
        "bay_id": "string",
        "timestamp": "float (unix epoch)",
        "diagnosis": "string",
        "confidence": "float 0.0–1.0",
        "causal_reasoning": "string",
        "spread_risk": {
            "at_risk_bays": ["bay_id", "..."],
            "risk_level": "low | medium | high",
            "reasoning": "string",
        },
        "steps": [
            {
                "priority": "int 1–5",
                "action": "string",
                "rationale": "string",
                "expected_outcome": "string",
                "time_to_act_hours": "float",
            }
        ],
        "follow_up_interval_hours": "float",
        "alert_human": "bool",
        "summary_one_line": "string",
    },
    indent=2,
)

_SYSTEM_PROMPT = (
    "You are an expert plant pathologist and greenhouse systems analyst. "
    "Your task is to diagnose plant disease, assess cross-bay spread risk, "
    "and generate prioritized remediation steps. "
    "Respond with valid JSON only — no surrounding text, no markdown fences."
)

_USER_PROMPT_TEMPLATE = """\
Bay {bay_id} — {crop_variety} ({growth_stage}, day {day_of_cycle} of cycle) — anomaly detected.

[Image attached]

Sensor data — Bay {bay_id}, last 24 h:
{time_series}

Adjacent bays {neighbor_ids}:
{neighbor_data}

Prior anomalies this cycle:
{anomaly_log}

1. Identify the likely cause with step-by-step reasoning.
2. Assess whether adjacent bays show precursor signals in their sensor data even without visual symptoms.
3. Generate a prioritized remediation plan.

Return JSON matching this schema exactly:
{schema}
"""


def build_prompt(context: CloudContext) -> list[dict[str, Any]]:
    """
    Assemble the multimodal message list for the DashScope API.

    Returns a list of two dicts (system + user) ready for
    dashscope.MultiModalConversation.call(messages=...).
    The image is embedded as a base64 data URI inside the user content list.
    """
    event = context.event

    neighbor_ids = [n.bay_id for n in context.neighbor_data] if context.neighbor_data else ["none"]
    neighbor_text = _format_neighbor_data(context)
    anomaly_text = _format_anomaly_log(context)

    user_text = _USER_PROMPT_TEMPLATE.format(
        bay_id=event.bay_id,
        crop_variety=context.crop_variety,
        growth_stage=context.growth_stage,
        day_of_cycle=context.day_of_cycle,
        time_series=format_time_series(context.time_series.readings),
        neighbor_ids=", ".join(neighbor_ids),
        neighbor_data=neighbor_text,
        anomaly_log=anomaly_text,
        schema=_RESPONSE_SCHEMA_HINT,
    )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "image": f"data:image/jpeg;base64,{event.image_b64}",
                },
                {
                    "text": user_text,
                },
            ],
        },
    ]
    return messages


def parse_response(raw: str) -> RemediationPlan:
    """
    Extract JSON from raw model output and validate against RemediationPlan.

    Args:
        raw: Raw string returned by the model.

    Returns:
        Validated RemediationPlan instance.

    Raises:
        ValueError: If no JSON can be extracted from the response.
        pydantic.ValidationError: If the JSON doesn't match RemediationPlan schema.
    """
    # Strip markdown code fences if the model wrapped the JSON anyway
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()

    # Find the outermost JSON object
    json_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not json_match:
        logger.error("no_json_in_response", raw_preview=raw[:200])
        raise ValueError(f"No JSON object found in model response: {raw[:200]!r}")

    json_str = json_match.group()
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        logger.error("json_decode_failed", error=str(exc), json_preview=json_str[:200])
        raise ValueError(f"Malformed JSON in model response: {exc}") from exc

    try:
        plan = RemediationPlan(**data)
    except ValidationError as exc:
        logger.error("schema_validation_failed", errors=exc.errors())
        raise

    logger.debug("response_parsed", diagnosis=plan.diagnosis, steps=len(plan.steps))
    return plan


def format_time_series(readings: list) -> str:
    """
    Format a list of SensorDataPoint or dict records into a compact ASCII table.
    Keeps the prompt token count manageable by down-sampling to at most 24 rows.
    """
    if not readings:
        return "(no sensor history available)"

    # Down-sample: take up to 24 evenly-spaced readings
    step = max(1, len(readings) // 24)
    sample = readings[::step][:24]

    header = "  Time (UTC)   Temp°C  RH%   CO₂ppm  kPa    Soil%"
    separator = "  " + "-" * 52
    rows = [header, separator]

    for r in sample:
        # Accept both Pydantic model instances and plain dicts
        if hasattr(r, "timestamp"):
            ts = r.timestamp
            temp = r.temperature_c
            rh = r.humidity_pct
            co2 = r.co2_ppm
            pres = r.pressure_hpa
            soil = r.soil_moisture_pct
        else:
            ts = r["timestamp"]
            temp = r["temperature_c"]
            rh = r["humidity_pct"]
            co2 = r["co2_ppm"]
            pres = r["pressure_hpa"]
            soil = r["soil_moisture_pct"]

        dt = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%H:%M")
        rows.append(
            f"  {dt:>8}    {temp:>5.1f}  {rh:>4.1f}  {co2:>6.0f}  {pres:>6.1f}  {soil:>5.1f}"
        )

    return "\n".join(rows)


def _format_neighbor_data(context: CloudContext) -> str:
    if not context.neighbor_data:
        return "(no adjacent bay data)"
    parts = []
    for neighbor in context.neighbor_data:
        ts_str = format_time_series(neighbor.recent_readings)
        anomaly_str = (
            "; ".join(neighbor.recent_anomalies) if neighbor.recent_anomalies else "none"
        )
        parts.append(
            f"Bay {neighbor.bay_id} (node {neighbor.node_id}):\n"
            f"{ts_str}\n"
            f"  Recent anomalies: {anomaly_str}"
        )
    return "\n\n".join(parts)


def _format_anomaly_log(context: CloudContext) -> str:
    if not context.anomaly_log:
        return "(none this cycle)"
    lines = []
    for entry in sorted(context.anomaly_log, key=lambda e: e.timestamp):
        dt = datetime.fromtimestamp(entry.timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"  [{dt}] {entry.label} — {entry.disease_name or 'unclassified'}, "
            f"severity {entry.severity}: {entry.summary}"
        )
    return "\n".join(lines)
