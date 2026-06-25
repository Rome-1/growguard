"""
Unit tests for cloud/reasoning.py.

Tests:
  - build_prompt produces the expected multimodal message structure
  - parse_response succeeds on valid JSON
  - parse_response raises ValueError on response with no JSON
  - parse_response raises ValueError on malformed JSON
  - parse_response raises ValidationError on schema violation
  - format_time_series produces an ASCII table
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

# Ensure cloud/ is on the import path
sys.path.insert(0, str(Path(__file__).parent.parent / "cloud"))

from reasoning import build_prompt, format_time_series, parse_response
from schema import (
    AnomalyEvent,
    CloudContext,
    SensorDataPoint,
    SensorTimeSeries,
    SpreadRisk,
    RemediationStep,
    RemediationPlan,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_anomaly_event() -> AnomalyEvent:
    return AnomalyEvent(
        node_id="node-02",
        bay_id="B-05",
        timestamp=1_700_000_000.0,
        label="anomaly",
        confidence=0.87,
        disease_name="botrytis",
        affected_parts=["lower_leaves", "stem_base"],
        severity=7,
        temperature_c=23.5,
        humidity_pct=91.0,
        co2_ppm=860.0,
        pressure_hpa=1012.3,
        soil_moisture_pct=74.0,
        image_b64="AAEC/w==",  # minimal base64 placeholder
    )


def _make_sensor_readings(n: int = 5) -> list[SensorDataPoint]:
    base_ts = 1_700_000_000.0 - n * 3600
    return [
        SensorDataPoint(
            timestamp=base_ts + i * 3600,
            temperature_c=22.0 + i * 0.3,
            humidity_pct=80.0 + i * 1.5,
            co2_ppm=500.0 + i * 20,
            pressure_hpa=1013.0,
            soil_moisture_pct=65.0,
        )
        for i in range(n)
    ]


def _make_context() -> CloudContext:
    event = _make_anomaly_event()
    return CloudContext(
        event=event,
        crop_variety="Solanum lycopersicum (Roma)",
        growth_stage="flowering",
        day_of_cycle=42,
        time_series=SensorTimeSeries(
            bay_id="B-05",
            node_id="node-02",
            readings=_make_sensor_readings(8),
        ),
    )


def _make_valid_plan_dict(bay_id: str = "B-05") -> dict:
    return {
        "bay_id": bay_id,
        "timestamp": 1_700_001_000.0,
        "diagnosis": "Botrytis cinerea (grey mould)",
        "confidence": 0.91,
        "causal_reasoning": "High humidity combined with dense canopy...",
        "spread_risk": {
            "at_risk_bays": ["B-04", "B-06"],
            "risk_level": "high",
            "reasoning": "Adjacent bays share ventilation circuit.",
        },
        "steps": [
            {
                "priority": 1,
                "action": "Reduce humidity below 80% via ventilation",
                "rationale": "Botrytis sporulates above 85% RH",
                "expected_outcome": "Halt spore production within 4 h",
                "time_to_act_hours": 0.5,
            }
        ],
        "follow_up_interval_hours": 4.0,
        "alert_human": True,
        "summary_one_line": "Bay B-05: botrytis detected, severity 7/10 — ventilate immediately",
    }


# ---------------------------------------------------------------------------
# Tests: build_prompt
# ---------------------------------------------------------------------------

class TestBuildPrompt(unittest.TestCase):
    def test_returns_two_messages(self):
        ctx = _make_context()
        messages = build_prompt(ctx)
        self.assertEqual(len(messages), 2)

    def test_first_message_is_system(self):
        ctx = _make_context()
        messages = build_prompt(ctx)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("plant pathologist", messages[0]["content"])

    def test_second_message_is_user(self):
        ctx = _make_context()
        messages = build_prompt(ctx)
        self.assertEqual(messages[1]["role"], "user")

    def test_user_content_is_list_with_image_and_text(self):
        ctx = _make_context()
        messages = build_prompt(ctx)
        content = messages[1]["content"]
        self.assertIsInstance(content, list)
        types = [item.get("image") for item in content]
        # Image entry should be a data URI
        self.assertTrue(any(t is not None and t.startswith("data:image") for t in types))
        # Text entry should contain bay and crop info
        texts = [item.get("text", "") for item in content]
        combined = " ".join(texts)
        self.assertIn("B-05", combined)
        self.assertIn("Roma", combined)

    def test_user_text_contains_day_of_cycle(self):
        ctx = _make_context()
        messages = build_prompt(ctx)
        text_parts = [item.get("text", "") for item in messages[1]["content"]]
        combined = " ".join(text_parts)
        self.assertIn("42", combined)

    def test_user_text_contains_growth_stage(self):
        ctx = _make_context()
        messages = build_prompt(ctx)
        text_parts = [item.get("text", "") for item in messages[1]["content"]]
        combined = " ".join(text_parts)
        self.assertIn("flowering", combined)

    def test_no_neighbor_data_fallback_text(self):
        ctx = _make_context()
        messages = build_prompt(ctx)
        text_parts = [item.get("text", "") for item in messages[1]["content"]]
        combined = " ".join(text_parts)
        self.assertIn("none", combined.lower())


# ---------------------------------------------------------------------------
# Tests: parse_response
# ---------------------------------------------------------------------------

class TestParseResponse(unittest.TestCase):
    def test_valid_json_returns_plan(self):
        raw = json.dumps(_make_valid_plan_dict())
        plan = parse_response(raw)
        self.assertEqual(plan.diagnosis, "Botrytis cinerea (grey mould)")
        self.assertEqual(plan.spread_risk.risk_level, "high")
        self.assertAlmostEqual(plan.confidence, 0.91)
        self.assertTrue(plan.alert_human)
        self.assertEqual(len(plan.steps), 1)

    def test_valid_json_wrapped_in_markdown_fence(self):
        raw = "```json\n" + json.dumps(_make_valid_plan_dict()) + "\n```"
        plan = parse_response(raw)
        self.assertEqual(plan.bay_id, "B-05")

    def test_valid_json_with_surrounding_text(self):
        """Model may output prose before/after the JSON — parser should extract it."""
        data = json.dumps(_make_valid_plan_dict())
        raw = f"Here is my analysis:\n\n{data}\n\nI hope this helps."
        plan = parse_response(raw)
        self.assertEqual(plan.bay_id, "B-05")

    def test_raises_value_error_on_no_json(self):
        raw = "I cannot identify the disease from this image."
        with self.assertRaises(ValueError) as ctx:
            parse_response(raw)
        self.assertIn("No JSON", str(ctx.exception))

    def test_raises_value_error_on_malformed_json(self):
        raw = '{"bay_id": "B-05", "diagnosis": "botrytis"'  # truncated, no closing brace
        with self.assertRaises(ValueError) as ctx:
            parse_response(raw)
        # May raise either "No JSON" (regex fails) or "Malformed JSON"
        msg = str(ctx.exception)
        self.assertTrue("JSON" in msg or "json" in msg.lower())

    def test_raises_validation_error_on_schema_violation(self):
        from pydantic import ValidationError
        bad = _make_valid_plan_dict()
        bad["confidence"] = 2.5  # must be 0.0–1.0
        raw = json.dumps(bad)
        with self.assertRaises(ValidationError):
            parse_response(raw)

    def test_raises_validation_error_on_missing_required_field(self):
        from pydantic import ValidationError
        bad = _make_valid_plan_dict()
        del bad["diagnosis"]
        raw = json.dumps(bad)
        with self.assertRaises(ValidationError):
            parse_response(raw)

    def test_step_priority_bounds(self):
        from pydantic import ValidationError
        bad = _make_valid_plan_dict()
        bad["steps"][0]["priority"] = 0  # must be 1–5
        raw = json.dumps(bad)
        with self.assertRaises(ValidationError):
            parse_response(raw)


# ---------------------------------------------------------------------------
# Tests: format_time_series
# ---------------------------------------------------------------------------

class TestFormatTimeSeries(unittest.TestCase):
    def test_empty_returns_placeholder(self):
        result = format_time_series([])
        self.assertIn("no sensor history", result)

    def test_single_reading_renders_row(self):
        readings = _make_sensor_readings(1)
        result = format_time_series(readings)
        self.assertIn("Temp", result)
        self.assertIn("RH", result)
        # One data row plus header and separator = 3 lines minimum
        lines = [l for l in result.splitlines() if l.strip()]
        self.assertGreaterEqual(len(lines), 3)

    def test_large_dataset_capped_at_24_rows(self):
        readings = _make_sensor_readings(100)
        result = format_time_series(readings)
        # Header + separator + max 24 data rows
        data_lines = [
            l for l in result.splitlines()
            if l.strip() and not l.strip().startswith("-") and "Temp" not in l
        ]
        self.assertLessEqual(len(data_lines), 24)

    def test_values_appear_in_output(self):
        readings = _make_sensor_readings(3)
        result = format_time_series(readings)
        # Temperature values should appear somewhere in the table
        self.assertIn("22.0", result)

    def test_accepts_dict_records(self):
        """format_time_series should accept plain dicts as well as Pydantic models."""
        dicts = [
            {
                "timestamp": 1_700_000_000.0 + i * 3600,
                "temperature_c": 20.0 + i,
                "humidity_pct": 70.0,
                "co2_ppm": 600.0,
                "pressure_hpa": 1010.0,
                "soil_moisture_pct": 60.0,
            }
            for i in range(3)
        ]
        result = format_time_series(dicts)
        self.assertIn("20.0", result)


if __name__ == "__main__":
    unittest.main()
