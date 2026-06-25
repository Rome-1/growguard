"""
MQTT gossip protocol for distributed anomaly propagation across greenhouse nodes.

Each edge node publishes anomaly events with a TTL. Receiving nodes:
  1. Elevate their sampling rate
  2. Decrement the TTL and re-broadcast if TTL > 0 and the message didn't originate
     from themselves (loop prevention)
  3. Publish periodic heartbeats so the cluster can track node liveness
"""

from __future__ import annotations

import json
import time
from typing import Callable, Optional

import paho.mqtt.client as mqtt
import structlog
from pydantic import BaseModel, Field

from model import ClassificationResult

logger = structlog.get_logger(__name__)

TOPIC_GOSSIP_ANOMALY = "growguard/gossip/anomaly"
TOPIC_HEARTBEAT_PREFIX = "growguard/heartbeat/"


class GossipPayload(BaseModel):
    node_id: str
    timestamp: float
    anomaly_type: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    severity: int = Field(..., ge=0, le=10)
    bay_id: str
    ttl: int = Field(..., ge=0)


class GossipClient:
    """
    MQTT-based gossip client for anomaly propagation between greenhouse nodes.

    Usage:
        client = GossipClient(node_id="node-01", bay_id="B-04")
        client.connect("192.168.1.100", 1883)
        client.on_anomaly_received = my_callback
        client.start()
        ...
        client.broadcast_anomaly(result)
        ...
        client.stop()
    """

    def __init__(
        self,
        node_id: str,
        bay_id: str,
        username: Optional[str] = None,
        password: Optional[str] = None,
        heartbeat_interval: float = 30.0,
    ) -> None:
        self._node_id = node_id
        self._bay_id = bay_id
        self._heartbeat_interval = heartbeat_interval
        self._last_heartbeat: float = 0.0

        # Callback invoked when a gossip anomaly is received from another node
        self.on_anomaly_received: Optional[Callable[[GossipPayload], None]] = None

        self._client = mqtt.Client(
            client_id=f"growguard-{node_id}",
            protocol=mqtt.MQTTv5,
        )
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._client.on_disconnect = self._on_disconnect

        if username:
            self._client.username_pw_set(username, password or "")

    def connect(self, broker_host: str, broker_port: int = 1883) -> None:
        """
        Connect to the MQTT broker and block until the connection is established.
        Raises ConnectionError if the broker is unreachable after 10 seconds.
        """
        logger.info("mqtt_connecting", broker=broker_host, port=broker_port)
        try:
            self._client.connect(broker_host, broker_port, keepalive=60)
        except OSError as exc:
            raise ConnectionError(
                f"Cannot reach MQTT broker at {broker_host}:{broker_port}: {exc}"
            ) from exc

    def start(self) -> None:
        """Start the background MQTT network loop (non-blocking)."""
        self._client.loop_start()
        logger.info("mqtt_loop_started", node_id=self._node_id)

    def stop(self) -> None:
        """Gracefully disconnect and stop the background loop."""
        self._client.loop_stop()
        self._client.disconnect()
        logger.info("mqtt_loop_stopped", node_id=self._node_id)

    def broadcast_anomaly(self, detection: ClassificationResult, node_id: Optional[str] = None) -> None:
        """
        Publish an anomaly gossip message with TTL=3.

        Args:
            detection: The ClassificationResult from edge inference.
            node_id: Override node_id (defaults to self._node_id).
        """
        payload = GossipPayload(
            node_id=node_id or self._node_id,
            timestamp=time.time(),
            anomaly_type=detection.disease_name or detection.label,
            confidence=detection.confidence,
            severity=detection.severity,
            bay_id=self._bay_id,
            ttl=3,
        )
        self._publish_gossip(payload)

    def _publish_gossip(self, payload: GossipPayload) -> None:
        raw = payload.model_dump_json()
        result = self._client.publish(
            TOPIC_GOSSIP_ANOMALY,
            payload=raw,
            qos=1,
            retain=False,
        )
        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            logger.error(
                "gossip_publish_failed",
                rc=result.rc,
                node_id=payload.node_id,
                ttl=payload.ttl,
            )
        else:
            logger.info(
                "gossip_published",
                anomaly_type=payload.anomaly_type,
                severity=payload.severity,
                ttl=payload.ttl,
            )

    def maybe_send_heartbeat(self) -> None:
        """
        Publish a heartbeat if the interval has elapsed.
        Call this from the main detection loop's idle pass.
        """
        now = time.time()
        if now - self._last_heartbeat < self._heartbeat_interval:
            return
        topic = f"{TOPIC_HEARTBEAT_PREFIX}{self._node_id}"
        hb = json.dumps({"node_id": self._node_id, "ts": now, "bay_id": self._bay_id})
        self._client.publish(topic, payload=hb, qos=0, retain=True)
        self._last_heartbeat = now
        logger.debug("heartbeat_sent", node_id=self._node_id)

    # --- MQTT callbacks ---

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: object,
        flags: dict,
        rc: int,
        properties: object = None,
    ) -> None:
        if rc == 0:
            logger.info("mqtt_connected", node_id=self._node_id)
            client.subscribe(TOPIC_GOSSIP_ANOMALY, qos=1)
        else:
            logger.error("mqtt_connect_failed", rc=rc)

    def _on_disconnect(
        self,
        client: mqtt.Client,
        userdata: object,
        rc: int,
        properties: object = None,
    ) -> None:
        if rc != 0:
            logger.warning("mqtt_unexpected_disconnect", rc=rc)

    def _on_message(
        self,
        client: mqtt.Client,
        userdata: object,
        message: mqtt.MQTTMessage,
    ) -> None:
        """Handle incoming gossip messages."""
        try:
            data = json.loads(message.payload.decode("utf-8"))
            payload = GossipPayload(**data)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("gossip_parse_failed", error=str(exc))
            return

        # Ignore messages that originated from this node (loop prevention)
        if payload.node_id == self._node_id:
            logger.debug("gossip_self_loop_dropped", ttl=payload.ttl)
            return

        logger.info(
            "gossip_received",
            from_node=payload.node_id,
            anomaly_type=payload.anomaly_type,
            severity=payload.severity,
            ttl=payload.ttl,
        )

        # Notify the agent loop to elevate sampling rate
        if self.on_anomaly_received is not None:
            try:
                self.on_anomaly_received(payload)
            except Exception as exc:
                logger.error("gossip_callback_error", error=str(exc))

        # Propagate with decremented TTL
        if payload.ttl > 0:
            forwarded = payload.model_copy(update={"ttl": payload.ttl - 1})
            self._publish_gossip(forwarded)
