"""
GrowGuard edge agent — main detection loop for Raspberry Pi 5.

Captures images with Picamera2, runs quantized Qwen-VL-2B inference, controls
GPIO actuators, participates in MQTT gossip, and publishes anomaly events to
Alibaba Cloud Kafka.

Usage:
    python agent.py --node-id node-01 --config /opt/growguard/edge/config.yaml
    python agent.py --node-id node-01 --simulate   # no hardware required
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import structlog
import yaml

from actuators import ActuatorController
from gossip import GossipClient, GossipPayload
from model import ClassificationResult, QwenVLModel
from sensors import SensorReader, SensorReading

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(
        level=int(os.environ.get("LOG_LEVEL", "20"))  # 20 = INFO
    ),
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

logger = structlog.get_logger(__name__)

# Anomaly/critical detection levels that warrant immediate action
ACTIONABLE_LEVELS = {"anomaly", "critical"}


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------

def capture_image(capture_path: str, resolution: tuple[int, int], simulate: bool) -> str:
    """
    Capture a still image and save it to capture_path.
    In simulate mode, writes a small placeholder JPEG if no image exists.

    Returns the path to the saved image.
    """
    if simulate:
        path = Path(capture_path)
        if not path.exists():
            # Write a minimal 1x1 white JPEG for simulation
            from PIL import Image as PilImage
            img = PilImage.new("RGB", (64, 64), color=(200, 230, 200))
            img.save(str(path), "JPEG")
            logger.debug("simulated_capture_written", path=capture_path)
        return capture_path

    try:
        from picamera2 import Picamera2  # type: ignore[import]
        cam = Picamera2()
        config = cam.create_still_configuration(
            main={"size": tuple(resolution)}
        )
        cam.configure(config)
        cam.start()
        time.sleep(0.5)  # Allow auto-exposure to settle
        cam.capture_file(capture_path)
        cam.stop()
        cam.close()
        logger.debug("image_captured", path=capture_path, resolution=resolution)
        return capture_path
    except ImportError as exc:
        raise RuntimeError(
            "picamera2 is required for camera capture. "
            "Install it with: pip install picamera2"
        ) from exc
    except Exception as exc:
        logger.error("camera_capture_failed", error=str(exc))
        raise


def image_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ---------------------------------------------------------------------------
# Kafka publisher
# ---------------------------------------------------------------------------

def build_kafka_producer(bootstrap_servers: str, sasl_username: str, sasl_password: str):
    """
    Build and return a confluent-kafka Producer configured for Alibaba Cloud Kafka
    (SASL/SSL). Returns None if credentials are absent (skip publishing).
    """
    if not sasl_username:
        logger.warning("kafka_credentials_missing", action="skipping_kafka_publish")
        return None

    try:
        from confluent_kafka import Producer  # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError(
            "confluent-kafka is required for Kafka publishing. "
            "Install it with: pip install confluent-kafka"
        ) from exc

    producer = Producer(
        {
            "bootstrap.servers": bootstrap_servers,
            "security.protocol": "SASL_SSL",
            "sasl.mechanism": "PLAIN",
            "sasl.username": sasl_username,
            "sasl.password": sasl_password,
            "acks": "all",
            "retries": 3,
            "retry.backoff.ms": 500,
        }
    )
    logger.info("kafka_producer_created", bootstrap=bootstrap_servers)
    return producer


def publish_to_kafka(
    producer,
    topic: str,
    node_id: str,
    bay_id: str,
    result: ClassificationResult,
    sensor: SensorReading,
    image_b64: str,
) -> None:
    """Serialize detection event and publish to Kafka topic."""
    event = {
        "node_id": node_id,
        "bay_id": bay_id,
        "timestamp": sensor.timestamp,
        "label": result.label,
        "confidence": result.confidence,
        "disease_name": result.disease_name,
        "affected_parts": result.affected_parts,
        "severity": result.severity,
        "temperature_c": sensor.temperature_c,
        "humidity_pct": sensor.humidity_pct,
        "co2_ppm": sensor.co2_ppm,
        "pressure_hpa": sensor.pressure_hpa,
        "soil_moisture_pct": sensor.soil_moisture_pct,
        "image_b64": image_b64,
    }
    raw = json.dumps(event).encode("utf-8")
    try:
        producer.produce(topic, value=raw, key=node_id.encode("utf-8"))
        producer.poll(0)
        logger.info("kafka_event_published", label=result.label, topic=topic)
    except Exception as exc:
        logger.error("kafka_publish_failed", topic=topic, error=str(exc))


# ---------------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------------

class GrowGuardAgent:
    def __init__(self, node_id: str, cfg: dict, simulate: bool = False) -> None:
        self._node_id = node_id
        self._cfg = cfg
        self._simulate = simulate
        self._running = False

        # Sampling state
        self._interval: float = cfg["sampling"]["default_interval"]
        self._elevated_until: float = 0.0
        self._elevated_interval: float = cfg["sampling"]["elevated_interval"]
        self._elevated_duration: float = cfg["sampling"]["elevated_duration"]

        # Subsystems (initialized in start())
        self._model: Optional[QwenVLModel] = None
        self._sensors: Optional[SensorReader] = None
        self._actuators: Optional[ActuatorController] = None
        self._gossip: Optional[GossipClient] = None
        self._kafka_producer = None

    def start(self) -> None:
        """Initialize all subsystems."""
        logger.info("agent_starting", node_id=self._node_id, simulate=self._simulate)

        # Model
        self._model = QwenVLModel(
            checkpoint_path=self._cfg["model"]["checkpoint_path"],
            device=self._cfg["model"]["device"],
        )
        if not self._simulate:
            self._model.load()
        else:
            logger.info("simulate_mode_skipping_model_load")

        # Sensors
        self._sensors = SensorReader(node_id=self._node_id)

        # Actuators
        act_cfg = self._cfg["actuators"]
        self._actuators = ActuatorController(
            ventilation_pin=act_cfg["ventilation_pin"],
            alert_led_pin=act_cfg["alert_led_pin"],
            simulate=act_cfg.get("simulate", False) or self._simulate,
        )

        # Kafka
        k = self._cfg["kafka"]
        self._kafka_producer = build_kafka_producer(
            bootstrap_servers=k["bootstrap_servers"],
            sasl_username=k.get("sasl_username", ""),
            sasl_password=k.get("sasl_password", ""),
        )

        # Gossip / MQTT
        mqtt_cfg = self._cfg["mqtt"]
        self._gossip = GossipClient(
            node_id=self._node_id,
            bay_id=self._cfg["bay_id"],
            username=mqtt_cfg.get("username"),
            password=mqtt_cfg.get("password"),
        )
        self._gossip.on_anomaly_received = self._on_gossip_anomaly
        try:
            self._gossip.connect(mqtt_cfg["broker_host"], mqtt_cfg["broker_port"])
            self._gossip.start()
        except ConnectionError as exc:
            logger.warning("mqtt_unavailable", error=str(exc), action="continuing_without_gossip")

        logger.info("agent_started", node_id=self._node_id)

    def _on_gossip_anomaly(self, payload: GossipPayload) -> None:
        """Elevate sampling rate when a neighbour reports an anomaly."""
        now = time.time()
        self._elevated_until = now + self._elevated_duration
        logger.info(
            "sampling_elevated",
            trigger="gossip",
            from_node=payload.node_id,
            until=self._elevated_until,
            interval=self._elevated_interval,
        )

    def _current_interval(self) -> float:
        if time.time() < self._elevated_until:
            return self._elevated_interval
        return self._interval

    def run(self) -> None:
        """Main detection loop. Runs until SIGTERM or KeyboardInterrupt."""
        self._running = True
        logger.info("detection_loop_running", node_id=self._node_id)

        while self._running:
            loop_start = time.time()
            try:
                self._detection_pass()
            except Exception as exc:
                logger.error("detection_pass_error", error=str(exc), exc_info=True)

            if self._gossip:
                self._gossip.maybe_send_heartbeat()

            elapsed = time.time() - loop_start
            sleep_for = max(0.0, self._current_interval() - elapsed)
            logger.debug("loop_sleeping", seconds=round(sleep_for, 1))
            time.sleep(sleep_for)

    def _detection_pass(self) -> None:
        """Single capture → infer → act cycle."""
        cam_cfg = self._cfg["camera"]
        capture_path = cam_cfg["capture_path"]
        resolution = tuple(cam_cfg["resolution"])

        # 1. Capture
        image_path = capture_image(capture_path, resolution, self._simulate)

        # 2. Read sensors
        reading = self._sensors.read()
        logger.debug(
            "sensor_snapshot",
            temp=reading.temperature_c,
            humidity=reading.humidity_pct,
            co2=reading.co2_ppm,
        )

        # 3. Inference
        if self._simulate:
            # In simulation mode, return a canned result so we can test the full pipeline
            result = ClassificationResult(
                label="healthy",
                confidence=0.95,
            )
        else:
            result = self._model.classify(image_path)

        logger.info(
            "inference_result",
            label=result.label,
            confidence=round(result.confidence, 3),
            disease=result.disease_name,
            severity=result.severity,
        )

        # 4. React if actionable
        if result.label in ACTIONABLE_LEVELS:
            self._handle_anomaly(result, reading, image_path)

        # 5. Always update actuator display
        self._actuators.trigger_alert(result.label)

    def _handle_anomaly(
        self,
        result: ClassificationResult,
        reading: SensorReading,
        image_path: str,
    ) -> None:
        """Publish gossip, publish to Kafka."""
        logger.info(
            "anomaly_detected",
            label=result.label,
            disease=result.disease_name,
            severity=result.severity,
        )

        # Gossip to neighbours
        if self._gossip:
            try:
                self._gossip.broadcast_anomaly(result)
            except Exception as exc:
                logger.error("gossip_broadcast_failed", error=str(exc))

        # Publish to cloud Kafka
        if self._kafka_producer:
            try:
                image_b64 = image_to_b64(image_path)
                publish_to_kafka(
                    producer=self._kafka_producer,
                    topic=self._cfg["kafka"]["topic"],
                    node_id=self._node_id,
                    bay_id=self._cfg["bay_id"],
                    result=result,
                    sensor=reading,
                    image_b64=image_b64,
                )
            except Exception as exc:
                logger.error("kafka_event_failed", error=str(exc))

    def stop(self) -> None:
        """Graceful shutdown."""
        logger.info("agent_stopping", node_id=self._node_id)
        self._running = False

        if self._gossip:
            self._gossip.stop()
        if self._actuators:
            self._actuators.cleanup()
        if self._sensors:
            self._sensors.close()
        if self._model:
            self._model.unload()
        if self._kafka_producer:
            self._kafka_producer.flush(timeout=5)

        logger.info("agent_stopped", node_id=self._node_id)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GrowGuard edge detection agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--node-id",
        required=True,
        help="Unique identifier for this edge node (e.g. node-01)",
    )
    parser.add_argument(
        "--config",
        default="/opt/growguard/edge/config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run in simulation mode (no camera, GPIO, or real model required)",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()

    cfg = load_config(args.config)
    # Override node_id from CLI argument (takes precedence over config file)
    cfg["node_id"] = args.node_id

    agent = GrowGuardAgent(node_id=args.node_id, cfg=cfg, simulate=args.simulate)

    def _handle_sigterm(signum: int, frame: object) -> None:
        logger.info("sigterm_received")
        agent.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        agent.start()
        agent.run()
    except KeyboardInterrupt:
        logger.info("keyboard_interrupt")
    finally:
        agent.stop()


if __name__ == "__main__":
    main()
