"""
GrowGuard cloud worker — Kafka consumer + analysis pipeline.

For each anomaly event consumed from the growguard-anomalies topic:
  1. Deserialize and validate the AnomalyEvent
  2. Assemble CloudContext (fetch 24h sensor history from RDS, neighbour snapshots)
  3. Call QwenCloudClient.analyze_anomaly()
  4. Persist RemediationPlan to RDS
  5. Archive image to Alibaba Cloud OSS (via S3-compatible API)
  6. Send SMS and dashboard notification

Usage:
    python worker.py --config /opt/growguard/cloud/config.yaml
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import psycopg2
import psycopg2.extras
import structlog
import yaml

from notifier import Notifier
from qwen_client import QwenCloudClient
from schema import (
    AnomalyEvent,
    CloudContext,
    NeighborSnapshot,
    PriorAnomaly,
    SensorDataPoint,
    SensorTimeSeries,
)

# ---------------------------------------------------------------------------
# Logging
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
        level=int(os.environ.get("LOG_LEVEL", "20"))
    ),
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

def get_db_connection(dsn: str):
    conn = psycopg2.connect(dsn)
    conn.autocommit = False
    return conn


def fetch_time_series(conn, bay_id: str, node_id: str, hours: int = 24) -> SensorTimeSeries:
    """
    Pull the last `hours` hours of sensor readings for a bay from RDS.
    Returns an empty SensorTimeSeries if no records found.
    """
    sql = """
        SELECT timestamp, temperature_c, humidity_pct, co2_ppm, pressure_hpa, soil_moisture_pct
        FROM sensor_readings
        WHERE bay_id = %s
          AND timestamp > extract(epoch from now()) - %s
        ORDER BY timestamp ASC
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, (bay_id, hours * 3600))
        rows = cur.fetchall()

    readings = [
        SensorDataPoint(
            timestamp=float(row["timestamp"]),
            temperature_c=float(row["temperature_c"]),
            humidity_pct=float(row["humidity_pct"]),
            co2_ppm=float(row["co2_ppm"]),
            pressure_hpa=float(row["pressure_hpa"]),
            soil_moisture_pct=float(row["soil_moisture_pct"]),
        )
        for row in rows
    ]
    logger.debug("time_series_fetched", bay_id=bay_id, rows=len(readings))
    return SensorTimeSeries(bay_id=bay_id, node_id=node_id, readings=readings)


def fetch_neighbor_snapshots(conn, neighbor_bay_ids: list[str]) -> list[NeighborSnapshot]:
    """Fetch recent sensor readings for each neighbouring bay."""
    snapshots = []
    for bay_id in neighbor_bay_ids:
        sql = """
            SELECT node_id, timestamp, temperature_c, humidity_pct, co2_ppm,
                   pressure_hpa, soil_moisture_pct
            FROM sensor_readings
            WHERE bay_id = %s
              AND timestamp > extract(epoch from now()) - 7200
            ORDER BY timestamp DESC
            LIMIT 20
        """
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (bay_id,))
            rows = cur.fetchall()

        if not rows:
            continue

        node_id = rows[0]["node_id"]
        readings = [
            SensorDataPoint(
                timestamp=float(r["timestamp"]),
                temperature_c=float(r["temperature_c"]),
                humidity_pct=float(r["humidity_pct"]),
                co2_ppm=float(r["co2_ppm"]),
                pressure_hpa=float(r["pressure_hpa"]),
                soil_moisture_pct=float(r["soil_moisture_pct"]),
            )
            for r in reversed(rows)  # chronological order
        ]

        # Recent anomalies for this bay
        sql_anomalies = """
            SELECT label, disease_name, severity
            FROM anomaly_events
            WHERE bay_id = %s
              AND timestamp > extract(epoch from now()) - 86400
            ORDER BY timestamp DESC
            LIMIT 5
        """
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql_anomalies, (bay_id,))
            anom_rows = cur.fetchall()
        recent_anomalies = [
            f"{r['label']} ({r['disease_name'] or 'unclassified'}, sev {r['severity']})"
            for r in anom_rows
        ]

        snapshots.append(
            NeighborSnapshot(
                bay_id=bay_id,
                node_id=node_id,
                recent_readings=readings,
                recent_anomalies=recent_anomalies,
            )
        )
    return snapshots


def fetch_prior_anomalies(conn, bay_id: str, cycle_start_ts: float) -> list[PriorAnomaly]:
    """Return all anomalies for this bay since the start of the current growth cycle."""
    sql = """
        SELECT timestamp, label, disease_name, severity, summary
        FROM anomaly_events
        WHERE bay_id = %s AND timestamp >= %s
        ORDER BY timestamp ASC
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, (bay_id, cycle_start_ts))
        rows = cur.fetchall()
    return [
        PriorAnomaly(
            timestamp=float(r["timestamp"]),
            label=r["label"],
            disease_name=r["disease_name"],
            severity=r["severity"],
            summary=r["summary"] or "",
        )
        for r in rows
    ]


def persist_remediation_plan(conn, event: AnomalyEvent, plan) -> None:
    """Insert the remediation plan into the remediation_plans table."""
    sql = """
        INSERT INTO remediation_plans
            (bay_id, node_id, event_timestamp, diagnosis, confidence,
             causal_reasoning, spread_risk_level, steps_json,
             follow_up_interval_hours, alert_human, summary)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    with conn.cursor() as cur:
        cur.execute(
            sql,
            (
                event.bay_id,
                event.node_id,
                event.timestamp,
                plan.diagnosis,
                plan.confidence,
                plan.causal_reasoning,
                plan.spread_risk.risk_level,
                json.dumps([s.model_dump() for s in plan.steps]),
                plan.follow_up_interval_hours,
                plan.alert_human,
                plan.summary_one_line,
            ),
        )
    conn.commit()
    logger.info("plan_persisted", bay_id=event.bay_id, diagnosis=plan.diagnosis)


# ---------------------------------------------------------------------------
# OSS archive
# ---------------------------------------------------------------------------

def archive_image_to_oss(
    image_b64: str,
    bay_id: str,
    node_id: str,
    timestamp: float,
    bucket_name: str,
    endpoint_url: str,
    access_key_id: str,
    access_key_secret: str,
) -> str:
    """
    Upload the anomaly image to Alibaba Cloud OSS using the S3-compatible API.
    Returns the OSS object key.
    """
    try:
        import boto3  # type: ignore[import]
        from botocore.config import Config  # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError("boto3 is required for OSS archival") from exc

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=access_key_secret,
        config=Config(signature_version="s3v4"),
    )

    object_key = f"anomalies/{bay_id}/{node_id}/{int(timestamp)}.jpg"
    image_bytes = base64.b64decode(image_b64)

    s3.put_object(
        Bucket=bucket_name,
        Key=object_key,
        Body=image_bytes,
        ContentType="image/jpeg",
    )
    logger.info("image_archived", bucket=bucket_name, key=object_key)
    return object_key


# ---------------------------------------------------------------------------
# Kafka consumer
# ---------------------------------------------------------------------------

def build_consumer(cfg: dict):
    try:
        from confluent_kafka import Consumer, KafkaError, KafkaException  # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError("confluent-kafka is required") from exc

    kafka_cfg = cfg["kafka"]
    consumer_config = {
        "bootstrap.servers": kafka_cfg["bootstrap_servers"],
        "security.protocol": "SASL_SSL",
        "sasl.mechanism": "PLAIN",
        "sasl.username": kafka_cfg["sasl_username"],
        "sasl.password": kafka_cfg["sasl_password"],
        "group.id": kafka_cfg.get("consumer_group", "growguard-cloud-worker"),
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        "session.timeout.ms": 30000,
        "max.poll.interval.ms": 300000,
    }
    consumer = Consumer(consumer_config)
    consumer.subscribe([kafka_cfg["topic"]])
    logger.info("kafka_consumer_subscribed", topic=kafka_cfg["topic"])
    return consumer


# ---------------------------------------------------------------------------
# Main worker loop
# ---------------------------------------------------------------------------

class CloudWorker:
    def __init__(self, cfg: dict) -> None:
        self._cfg = cfg
        self._running = False

        self._db_conn = None
        self._qwen = QwenCloudClient(
            api_key=cfg["qwen"]["api_key"],
            model=cfg["qwen"].get("model", "qwen-vl-max"),
        )
        self._notifier = Notifier(
            sms_access_key_id=cfg["sms"]["access_key_id"],
            sms_access_key_secret=cfg["sms"]["access_key_secret"],
            sms_sign_name=cfg["sms"]["sign_name"],
            sms_template_code=cfg["sms"]["template_code"],
            dashboard_url=cfg["dashboard"]["webhook_url"],
            dashboard_base_url=cfg["dashboard"].get("base_url", "https://growguard.example.com"),
        )

    def start(self) -> None:
        logger.info("cloud_worker_starting")
        self._db_conn = get_db_connection(self._cfg["database"]["dsn"])
        self._consumer = build_consumer(self._cfg)
        self._running = True
        logger.info("cloud_worker_started")

    def run(self) -> None:
        from confluent_kafka import KafkaError, KafkaException  # type: ignore[import]

        logger.info("consumption_loop_running")
        while self._running:
            try:
                msg = self._consumer.poll(timeout=1.0)
            except KafkaException as exc:
                logger.error("kafka_poll_error", error=str(exc))
                time.sleep(1)
                continue

            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    logger.debug("partition_eof", partition=msg.partition())
                else:
                    logger.error("kafka_message_error", error=str(msg.error()))
                continue

            self._process_message(msg)

    def _process_message(self, msg) -> None:
        """
        Full processing pipeline for a single Kafka message.
        On any failure after successful API call, logs and moves on — we do not
        want a notification failure to stall offset commits.
        """
        try:
            raw = json.loads(msg.value().decode("utf-8"))
            event = AnomalyEvent(**raw)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.error(
                "message_deserialize_failed",
                offset=msg.offset(),
                partition=msg.partition(),
                error=str(exc),
            )
            self._consumer.commit(message=msg, asynchronous=False)
            return

        log = logger.bind(bay_id=event.bay_id, node_id=event.node_id, label=event.label)
        log.info("processing_anomaly_event", severity=event.severity)

        try:
            context = self._assemble_context(event)
            plan = self._qwen.analyze_anomaly(context)
        except Exception as exc:
            log.error("analysis_failed", error=str(exc), exc_info=True)
            # Don't commit — allow reprocessing on next restart
            return

        # Persist to RDS
        try:
            persist_remediation_plan(self._db_conn, event, plan)
        except Exception as exc:
            log.error("persist_failed", error=str(exc))
            self._db_conn.rollback()

        # Archive image to OSS
        oss_cfg = self._cfg.get("oss", {})
        if oss_cfg.get("bucket"):
            try:
                archive_image_to_oss(
                    image_b64=event.image_b64,
                    bay_id=event.bay_id,
                    node_id=event.node_id,
                    timestamp=event.timestamp,
                    bucket_name=oss_cfg["bucket"],
                    endpoint_url=oss_cfg["endpoint_url"],
                    access_key_id=oss_cfg["access_key_id"],
                    access_key_secret=oss_cfg["access_key_secret"],
                )
            except Exception as exc:
                log.error("oss_archive_failed", error=str(exc))

        # Notifications
        alert_phone = self._cfg.get("notifications", {}).get("sms_phone")
        if alert_phone and plan.alert_human:
            try:
                self._notifier.send_sms(alert_phone, plan, event.bay_id)
            except Exception as exc:
                log.error("sms_failed", error=str(exc))

        try:
            self._notifier.notify_dashboard(plan)
        except Exception as exc:
            log.error("dashboard_notify_failed", error=str(exc))

        # Commit only after successful analysis
        self._consumer.commit(message=msg, asynchronous=False)
        log.info("event_processed", diagnosis=plan.diagnosis)

    def _assemble_context(self, event: AnomalyEvent) -> CloudContext:
        """Pull database context and build CloudContext for Qwen-Max."""
        bay_cfg = self._cfg.get("bay_metadata", {}).get(event.bay_id, {})

        time_series = fetch_time_series(self._db_conn, event.bay_id, event.node_id)

        neighbor_bay_ids = bay_cfg.get("neighbors", [])
        neighbors = fetch_neighbor_snapshots(self._db_conn, neighbor_bay_ids)

        cycle_start_ts = float(bay_cfg.get("cycle_start_timestamp", 0.0))
        prior_anomalies = fetch_prior_anomalies(self._db_conn, event.bay_id, cycle_start_ts)

        return CloudContext(
            event=event,
            crop_variety=bay_cfg.get("crop_variety", "unknown"),
            growth_stage=bay_cfg.get("growth_stage", "unknown"),
            day_of_cycle=int(bay_cfg.get("day_of_cycle", 0)),
            time_series=time_series,
            neighbor_data=neighbors,
            anomaly_log=prior_anomalies,
        )

    def stop(self) -> None:
        logger.info("cloud_worker_stopping")
        self._running = False
        if hasattr(self, "_consumer"):
            self._consumer.close()
        if self._db_conn:
            self._db_conn.close()
        logger.info("cloud_worker_stopped")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GrowGuard cloud Kafka worker")
    parser.add_argument(
        "--config",
        default="/opt/growguard/cloud/config.yaml",
        help="Path to cloud config.yaml",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(p) as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    worker = CloudWorker(cfg)

    def _handle_sigterm(signum: int, frame: object) -> None:
        logger.info("sigterm_received")
        worker.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        worker.start()
        worker.run()
    except KeyboardInterrupt:
        logger.info("keyboard_interrupt")
    finally:
        worker.stop()


if __name__ == "__main__":
    main()
