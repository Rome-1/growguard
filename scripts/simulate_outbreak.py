"""
GrowGuard outbreak simulation tool.

Creates a fake anomaly payload as if a remote node just detected early-stage
botrytis and publishes it to both the MQTT gossip topic and the Kafka topic.
Useful for demoing the full pipeline without real hardware.

Usage:
    python simulate_outbreak.py --broker-host 192.168.1.100 \
        --kafka-bootstrap your-kafka.aliyuncs.com:9093 \
        --node-id node-02
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate a botrytis outbreak for GrowGuard demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--broker-host", default="localhost", help="MQTT broker hostname")
    parser.add_argument("--broker-port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument(
        "--kafka-bootstrap",
        default="",
        help="Kafka bootstrap servers (leave empty to skip Kafka publish)",
    )
    parser.add_argument(
        "--kafka-sasl-username",
        default="",
        help="Kafka SASL username",
    )
    parser.add_argument(
        "--kafka-sasl-password",
        default="",
        help="Kafka SASL password",
    )
    parser.add_argument("--node-id", default="node-02", help="Simulated source node ID")
    parser.add_argument("--bay-id", default="B-05", help="Simulated source bay ID")
    parser.add_argument(
        "--severity",
        type=int,
        default=6,
        choices=range(1, 11),
        metavar="1-10",
        help="Anomaly severity",
    )
    return parser.parse_args()


def _make_placeholder_image_b64() -> str:
    """Create a small green JPEG as a stand-in for the anomaly image."""
    try:
        from PIL import Image
        img = Image.new("RGB", (64, 64), color=(100, 180, 80))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except ImportError:
        # Return a minimal valid JPEG if Pillow not installed
        # This is the smallest valid JPEG: a 1x1 red pixel
        tiny = (
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
            b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
            b"\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\x1e"
            b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00"
            b"\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00"
            b"\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00"
            b"\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04\x04\x00\x00"
            b"\x01}\x01\x02\x03\x00\x04\x11\x05\x12!1A\x06\x13Qa\x07\"q\x142\x81"
            b"\x91\xa1\x08#B\xb1\xc1\x15R\xd1\xf0$3br\x82\t\n\x16\x17\x18\x19"
            b"\x1a%&'()*456789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz\x83\x84\x85\x86"
            b"\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99\x9a\xa2\xa3\xa4"
            b"\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7\xb8\xb9\xba\xc2"
            b"\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5\xd6\xd7\xd8\xd9"
            b"\xda\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf1\xf2\xf3\xf4\xf5"
            b"\xf6\xf7\xf8\xf9\xfa\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xfb\xd7"
            b"\xff\xd9"
        )
        return base64.b64encode(tiny).decode("utf-8")


def publish_mqtt(args: argparse.Namespace, gossip_payload: dict) -> None:
    """Publish the gossip anomaly payload to the MQTT broker."""
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        print("[SKIP] paho-mqtt not installed — skipping MQTT publish")
        return

    raw = json.dumps(gossip_payload).encode("utf-8")

    client = mqtt.Client(client_id="simulate-outbreak-tool", protocol=mqtt.MQTTv5)
    print(f"  Connecting to MQTT broker at {args.broker_host}:{args.broker_port}...")

    connected = [False]
    error_code = [None]

    def on_connect(c, userdata, flags, rc, properties=None):
        connected[0] = True
        error_code[0] = rc

    client.on_connect = on_connect
    try:
        client.connect(args.broker_host, args.broker_port, keepalive=30)
    except OSError as exc:
        print(f"  [ERROR] MQTT connect failed: {exc}")
        return

    client.loop_start()
    deadline = time.time() + 5.0
    while not connected[0] and time.time() < deadline:
        time.sleep(0.1)
    client.loop_stop()

    if not connected[0]:
        print("  [ERROR] MQTT connection timed out")
        return

    if error_code[0] != 0:
        print(f"  [ERROR] MQTT connection refused (rc={error_code[0]})")
        return

    result = client.publish(
        "growguard/gossip/anomaly",
        payload=raw,
        qos=1,
        retain=False,
    )
    client.disconnect()

    if result.rc == 0:
        print(f"  [OK] Published gossip to growguard/gossip/anomaly (TTL=3)")
    else:
        print(f"  [ERROR] MQTT publish failed (rc={result.rc})")


def publish_kafka(args: argparse.Namespace, kafka_event: dict) -> None:
    """Publish the full anomaly event to the Kafka topic."""
    if not args.kafka_bootstrap:
        print("[SKIP] --kafka-bootstrap not set — skipping Kafka publish")
        return

    try:
        from confluent_kafka import Producer
    except ImportError:
        print("[SKIP] confluent-kafka not installed — skipping Kafka publish")
        return

    kafka_cfg: dict = {
        "bootstrap.servers": args.kafka_bootstrap,
        "acks": "all",
    }
    if args.kafka_sasl_username:
        kafka_cfg.update(
            {
                "security.protocol": "SASL_SSL",
                "sasl.mechanism": "PLAIN",
                "sasl.username": args.kafka_sasl_username,
                "sasl.password": args.kafka_sasl_password,
            }
        )

    producer = Producer(kafka_cfg)
    raw = json.dumps(kafka_event).encode("utf-8")

    delivery_reports = []

    def on_delivery(err, msg):
        if err:
            delivery_reports.append(f"[ERROR] Delivery failed: {err}")
        else:
            delivery_reports.append(
                f"[OK] Delivered to {msg.topic()} partition {msg.partition()} offset {msg.offset()}"
            )

    producer.produce(
        "growguard-anomalies",
        value=raw,
        key=args.node_id.encode("utf-8"),
        callback=on_delivery,
    )
    producer.flush(timeout=10)

    for report in delivery_reports:
        print(f"  {report}")


def main() -> None:
    args = parse_args()
    ts = time.time()

    print("\n=== GrowGuard Outbreak Simulation ===\n")
    print(f"  Simulating early botrytis detection from {args.node_id} in bay {args.bay_id}")
    print(f"  Severity: {args.severity}/10")
    print(f"  Timestamp: {ts:.2f}\n")

    image_b64 = _make_placeholder_image_b64()

    # Gossip payload (no image — goes to all neighbouring nodes via MQTT)
    gossip_payload = {
        "node_id": args.node_id,
        "timestamp": ts,
        "anomaly_type": "botrytis",
        "confidence": 0.83,
        "severity": args.severity,
        "bay_id": args.bay_id,
        "ttl": 3,
    }

    # Full Kafka event (includes image for cloud analysis)
    kafka_event = {
        "node_id": args.node_id,
        "bay_id": args.bay_id,
        "timestamp": ts,
        "label": "anomaly",
        "confidence": 0.83,
        "disease_name": "botrytis",
        "affected_parts": ["lower_leaves", "stem_base"],
        "severity": args.severity,
        "temperature_c": 23.4,
        "humidity_pct": 91.2,
        "co2_ppm": 850.0,
        "pressure_hpa": 1013.5,
        "soil_moisture_pct": 72.0,
        "image_b64": image_b64,
    }

    print("--- MQTT gossip payload ---")
    print(json.dumps({k: v for k, v in gossip_payload.items()}, indent=2))
    print()
    print("--- Kafka event (image_b64 truncated) ---")
    display_event = dict(kafka_event)
    display_event["image_b64"] = kafka_event["image_b64"][:32] + "...(truncated)"
    print(json.dumps(display_event, indent=2))
    print()

    print("--- Publishing ---")
    publish_mqtt(args, gossip_payload)
    publish_kafka(args, kafka_event)

    print("\n=== Simulation complete ===\n")


if __name__ == "__main__":
    main()
