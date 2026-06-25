"""
Unit tests for the GrowGuard gossip protocol (edge/gossip.py).

Tests:
  - TTL is decremented on forward
  - Messages originating from self are not re-broadcast
  - Sampling rate is elevated on anomaly receipt
  - GossipPayload serializes and deserializes correctly
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

# Ensure edge/ is on the import path
sys.path.insert(0, str(Path(__file__).parent.parent / "edge"))

from gossip import GossipClient, GossipPayload, TOPIC_GOSSIP_ANOMALY
from model import ClassificationResult


def _make_payload(node_id: str = "node-02", ttl: int = 3, severity: int = 6) -> GossipPayload:
    return GossipPayload(
        node_id=node_id,
        timestamp=1_700_000_000.0,
        anomaly_type="botrytis",
        confidence=0.87,
        severity=severity,
        bay_id="B-05",
        ttl=ttl,
    )


def _make_mqtt_message(payload: GossipPayload) -> MagicMock:
    msg = MagicMock()
    msg.payload = payload.model_dump_json().encode("utf-8")
    return msg


class TestGossipTTLDecrement(unittest.TestCase):
    """GossipClient._on_message decrements TTL before re-broadcasting."""

    def _make_client(self) -> GossipClient:
        with patch("gossip.mqtt.Client") as MockClient:
            mock_mqtt = MockClient.return_value
            client = GossipClient(node_id="node-01", bay_id="B-04")
            client._client = mock_mqtt
            return client

    def test_ttl_decremented_on_forward(self):
        client = self._make_client()
        inbound = _make_payload(node_id="node-02", ttl=2)
        msg = _make_mqtt_message(inbound)

        client._on_message(client._client, None, msg)

        # _publish_gossip should have been called with TTL=1
        publish_calls = [
            call
            for call in client._client.publish.call_args_list
        ]
        self.assertEqual(len(publish_calls), 1)
        forwarded_raw = publish_calls[0].kwargs.get("payload") or publish_calls[0].args[1]
        forwarded = json.loads(forwarded_raw)
        self.assertEqual(forwarded["ttl"], 1)

    def test_ttl_zero_not_forwarded(self):
        client = self._make_client()
        inbound = _make_payload(node_id="node-02", ttl=0)
        msg = _make_mqtt_message(inbound)

        client._on_message(client._client, None, msg)

        client._client.publish.assert_not_called()

    def test_ttl_one_forwarded_then_done(self):
        client = self._make_client()
        inbound = _make_payload(node_id="node-02", ttl=1)
        msg = _make_mqtt_message(inbound)

        client._on_message(client._client, None, msg)

        publish_calls = client._client.publish.call_args_list
        self.assertEqual(len(publish_calls), 1)
        forwarded_raw = publish_calls[0].kwargs.get("payload") or publish_calls[0].args[1]
        forwarded = json.loads(forwarded_raw)
        self.assertEqual(forwarded["ttl"], 0)


class TestGossipSelfLoopPrevention(unittest.TestCase):
    """Messages originating from the receiving node are not re-broadcast."""

    def test_self_message_not_rebroadcast(self):
        with patch("gossip.mqtt.Client") as MockClient:
            mock_mqtt = MockClient.return_value
            client = GossipClient(node_id="node-01", bay_id="B-04")
            client._client = mock_mqtt

            # Message whose node_id matches this client
            self_payload = _make_payload(node_id="node-01", ttl=2)
            msg = _make_mqtt_message(self_payload)
            client._on_message(client._client, None, msg)

            mock_mqtt.publish.assert_not_called()

    def test_self_message_callback_not_invoked(self):
        with patch("gossip.mqtt.Client"):
            client = GossipClient(node_id="node-01", bay_id="B-04")
            client._client = MagicMock()

            callback = MagicMock()
            client.on_anomaly_received = callback

            self_payload = _make_payload(node_id="node-01", ttl=2)
            msg = _make_mqtt_message(self_payload)
            client._on_message(client._client, None, msg)

            callback.assert_not_called()

    def test_foreign_message_callback_invoked(self):
        with patch("gossip.mqtt.Client"):
            client = GossipClient(node_id="node-01", bay_id="B-04")
            client._client = MagicMock()

            callback = MagicMock()
            client.on_anomaly_received = callback

            foreign = _make_payload(node_id="node-03", ttl=2)
            msg = _make_mqtt_message(foreign)
            client._on_message(client._client, None, msg)

            callback.assert_called_once()
            received: GossipPayload = callback.call_args[0][0]
            self.assertEqual(received.node_id, "node-03")


class TestSamplingRateElevation(unittest.TestCase):
    """
    GossipClient.on_anomaly_received hook is invoked for foreign messages;
    the agent's sampling state is the caller's concern but the hook must fire.
    """

    def test_callback_receives_correct_payload(self):
        with patch("gossip.mqtt.Client"):
            client = GossipClient(node_id="node-01", bay_id="B-04")
            client._client = MagicMock()

            received_payloads = []
            client.on_anomaly_received = received_payloads.append

            inbound = _make_payload(node_id="node-02", ttl=3, severity=8)
            msg = _make_mqtt_message(inbound)
            client._on_message(client._client, None, msg)

            self.assertEqual(len(received_payloads), 1)
            self.assertEqual(received_payloads[0].severity, 8)
            self.assertEqual(received_payloads[0].anomaly_type, "botrytis")

    def test_no_callback_registered_does_not_raise(self):
        with patch("gossip.mqtt.Client"):
            client = GossipClient(node_id="node-01", bay_id="B-04")
            client._client = MagicMock()
            client.on_anomaly_received = None

            inbound = _make_payload(node_id="node-02", ttl=1)
            msg = _make_mqtt_message(inbound)
            # Must not raise even without a registered callback
            client._on_message(client._client, None, msg)


class TestGossipPayloadSerialization(unittest.TestCase):
    """GossipPayload round-trips through JSON correctly."""

    def test_serialize_roundtrip(self):
        original = _make_payload()
        raw = original.model_dump_json()
        restored = GossipPayload(**json.loads(raw))

        self.assertEqual(restored.node_id, original.node_id)
        self.assertAlmostEqual(restored.timestamp, original.timestamp)
        self.assertEqual(restored.anomaly_type, original.anomaly_type)
        self.assertAlmostEqual(restored.confidence, original.confidence)
        self.assertEqual(restored.severity, original.severity)
        self.assertEqual(restored.bay_id, original.bay_id)
        self.assertEqual(restored.ttl, original.ttl)

    def test_confidence_bounds_enforced(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            GossipPayload(
                node_id="node-01",
                timestamp=time.time(),
                anomaly_type="botrytis",
                confidence=1.5,  # invalid: > 1.0
                severity=5,
                bay_id="B-01",
                ttl=2,
            )

    def test_severity_bounds_enforced(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            GossipPayload(
                node_id="node-01",
                timestamp=time.time(),
                anomaly_type="botrytis",
                confidence=0.8,
                severity=11,  # invalid: > 10
                bay_id="B-01",
                ttl=2,
            )

    def test_ttl_non_negative_enforced(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            GossipPayload(
                node_id="node-01",
                timestamp=time.time(),
                anomaly_type="botrytis",
                confidence=0.8,
                severity=5,
                bay_id="B-01",
                ttl=-1,  # invalid
            )

    def test_topic_constant(self):
        self.assertEqual(TOPIC_GOSSIP_ANOMALY, "growguard/gossip/anomaly")


class TestBroadcastAnomaly(unittest.TestCase):
    """broadcast_anomaly() publishes to the correct topic with TTL=3."""

    def test_broadcast_sets_ttl_3(self):
        with patch("gossip.mqtt.Client") as MockClient:
            mock_mqtt = MockClient.return_value
            mock_mqtt.publish.return_value = MagicMock(rc=0)

            client = GossipClient(node_id="node-01", bay_id="B-04")
            client._client = mock_mqtt

            result = ClassificationResult(
                label="anomaly",
                confidence=0.91,
                disease_name="botrytis",
                severity=7,
            )
            client.broadcast_anomaly(result)

            mock_mqtt.publish.assert_called_once()
            call_kwargs = mock_mqtt.publish.call_args
            topic = call_kwargs.args[0] if call_kwargs.args else call_kwargs.kwargs["topic"]
            raw = call_kwargs.kwargs.get("payload") or call_kwargs.args[1]

            self.assertEqual(topic, TOPIC_GOSSIP_ANOMALY)
            data = json.loads(raw)
            self.assertEqual(data["ttl"], 3)
            self.assertEqual(data["node_id"], "node-01")
            self.assertEqual(data["anomaly_type"], "botrytis")


if __name__ == "__main__":
    unittest.main()
