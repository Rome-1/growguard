# GrowGuard

GrowGuard is a distributed plant disease detection system for commercial greenhouses. Quantized Qwen-VL-2B models run on Raspberry Pi nodes at the edge, making sub-100ms actuator decisions without cloud round-trips. When a node detects a disease anomaly, it gossips to its neighbors to tighten their sampling coverage, and simultaneously escalates to a Qwen-Max reasoning layer on Alibaba Cloud that correlates visual findings against multi-sensor time series and generates a remediation plan.

The design treats edge and cloud as complementary rather than interchangeable. The edge handles reflexive decisions — close the ventilation damper, raise an alert — because those need to be fast and local. The cloud handles deliberative reasoning — correlate this visual anomaly against 24 hours of humidity and CO2 data across adjacent bays — because that needs more compute than a Pi can offer and some latency is fine.

Built for the [Qwen Cloud EdgeAgent Hackathon](https://qwencloud-hackathon.devpost.com/).

---

## Architecture

Three layers:

**Edge nodes** run a 4-bit GPTQ quantized Qwen-VL-2B on each Raspberry Pi. Every 10 minutes (or 30 seconds when the gossip network is active), the node captures a frame, runs inference, and classifies it as `healthy`, `watch`, `anomaly`, or `critical`. On `anomaly` or `critical`, it fires GPIO actuators and publishes to MQTT.

**Gossip network** coordinates the edge nodes over a local MQTT broker. An anomaly detection triggers a broadcast to registered neighbors; those nodes elevate their sampling rate and forward the message with a TTL decrement (max 3 hops). No cloud involvement — the spatial awareness layer is entirely local, which means it keeps working if connectivity drops.

**Cloud reasoning** consumes anomaly events from an MQTT-to-Kafka bridge on Alibaba Cloud. A worker calls Qwen-Max with the anomaly image, 24-hour sensor time series for the affected bay and its neighbors, and crop metadata. Qwen-Max identifies the likely disease, checks whether adjacent bays show precursor signals in the climate data, and returns a prioritized remediation plan as structured JSON. That plan goes to a React dashboard and an SMS alert.

```
[Camera] → [Edge Qwen-VL-2B] → healthy? → continue cycle
                              → anomaly? → [GPIO actuator] + [MQTT gossip] + [Kafka publish]

[Kafka] → [Cloud Worker] → [Qwen-Max reasoning] → [RDS log] + [OSS image] + [Dashboard] + [SMS]

[MQTT gossip] → [Neighbor nodes] → elevate sampling rate → continue detection
```

---

## Hardware BOM (per node, ~$120)

- Raspberry Pi 5 (8GB)
- Arducam 12MP camera module
- Waveshare SenseHAT (temperature, humidity, CO2, pressure)
- PoE HAT (single-cable power + network)
- Soil moisture sensor (I2C)

---

## How the gossip protocol works

Each node maintains a neighbor registry in `config.yaml` — a list of other node IDs on the same MQTT broker. When a node detects an anomaly, it publishes to `growguard/gossip/anomaly` with a payload containing its node ID, the anomaly type and confidence, and a TTL of 3.

Any node that receives this message and hasn't seen it from itself will: elevate its sampling interval to 30 seconds for 20 minutes, then re-publish the message with TTL decremented. At TTL=0, forwarding stops. The result is that a zone roughly 3 hops wide around the detection point goes into heightened vigilance, without any central coordinator.

The TTL bound keeps the protocol from flooding the broker in a large deployment. In a dense greenhouse with many nodes, you'd probably want to tune this — a TTL of 3 with a neighbor fanout of 4 covers up to ~85 nodes in theory, though in practice the spatial layout of the greenhouse means most paths terminate well before that.

```python
# edge/gossip.py

GOSSIP_TOPIC = "growguard/gossip/anomaly"

def broadcast_anomaly(client, node_id, detection):
    payload = {
        "node_id": node_id,
        "timestamp": time.time(),
        "anomaly_type": detection["disease"],
        "confidence": detection["confidence"],
        "ttl": 3,
    }
    client.publish(GOSSIP_TOPIC, json.dumps(payload), qos=1)

def on_gossip_received(client, userdata, msg):
    data = json.loads(msg.payload)
    if data["ttl"] > 0 and data["node_id"] != userdata["node_id"]:
        userdata["sampling_interval"] = 30        # seconds
        userdata["elevated_until"] = time.time() + 1200  # 20 minutes
        data["ttl"] -= 1
        client.publish(GOSSIP_TOPIC, json.dumps(data), qos=1)
```

---

## Getting started

### Edge node setup

Install dependencies:

```bash
pip install transformers auto-gptq paho-mqtt RPi.GPIO smbus2
```

Quantize the model (run once, takes ~20 minutes on a machine with a GPU; the quantized weights can then be copied to each Pi):

```bash
python scripts/quantize.py \
  --model Qwen/Qwen-VL \
  --output ./models/qwen-vl-2b-4bit \
  --calibration-dir ./data/calibration_images
```

Configure the node by editing `edge/config.yaml`:

```yaml
node_id: node-01
neighbors:
  - node-02
  - node-03
mqtt_broker: 192.168.1.100
sampling_interval: 600       # seconds, default
elevated_interval: 30        # seconds, when gossip active
elevated_duration: 1200      # seconds
bay_id: bay-01
crop_variety: tomato
growth_stage: vegetative
```

Run the agent:

```bash
python edge/agent.py --config edge/config.yaml
```

The agent loop: capture frame → run inference → if anomaly, fire GPIO and broadcast gossip → publish sensor readings to MQTT every 60 seconds regardless of detection result.

### Cloud setup

Provision Alibaba Cloud resources with Terraform:

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# fill in your Alibaba Cloud credentials and region
terraform init
terraform apply
```

This creates: ECS instance (ecs.g7.large), Kafka topic, RDS PostgreSQL instance, OSS bucket, SMS service binding.

Set environment variables on the ECS instance:

```bash
export DASHSCOPE_API_KEY=sk-...
export RDS_HOST=...
export RDS_PASSWORD=...
export OSS_BUCKET=growguard-anomalies
export SMS_SIGN_NAME=GrowGuard
export SMS_TEMPLATE_CODE=SMS_...
```

Run the cloud worker:

```bash
pip install dashscope kafka-python psycopg2 oss2 pydantic
python cloud/worker.py
```

The worker consumes from Kafka, calls Qwen-Max for each anomaly event, writes results to RDS and images to OSS, sends SMS, and pushes to the dashboard websocket.

### Dashboard

```bash
cd dashboard
npm install
npm run dev
```

The dashboard connects to the cloud worker via websocket and renders a bay map heatmap, anomaly event feed, and remediation plan cards.

---

## Running the demo simulation

`scripts/simulate_outbreak.py` publishes a synthetic anomaly event as if it came from a real node — useful for testing the cloud stack without hardware.

```bash
python scripts/simulate_outbreak.py \
  --node node-02 \
  --disease botrytis \
  --confidence 0.87 \
  --image data/sample_images/botrytis_early.jpg
```

---

## Alibaba Cloud services used

| Service | Purpose |
|---|---|
| ECS (ecs.g7.large) | Cloud worker host |
| Message Queue for Apache Kafka | MQTT-to-cloud event bridge |
| ApsaraDB RDS (PostgreSQL) | Time series, anomaly log, crop metadata |
| Object Storage Service | Anomaly image archival |
| Alibaba Cloud SMS | Agronomist notifications |

---

## Models

- **Qwen-VL-2B** (quantized, edge): 4-bit GPTQ, calibrated on PlantVillage. Runs in ~2.1GB RAM on Pi 5. Fine-tuned via LoRA on greenhouse-specific augmentations of PlantVillage if time allows — see `scripts/finetune.py`.
- **Qwen-Max** (cloud reasoning): multimodal (`qwen-vl-max`), called via DashScope API. Falls back to text-only if the image was already described by the edge model.

---

## License

MIT
