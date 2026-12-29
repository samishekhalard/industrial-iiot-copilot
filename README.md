# Industrial IIoT Copilot

> SCADA/IIoT Predictive Maintenance & LLM Operator Copilot  
> Python · PyTorch LSTM · LangGraph RCA Agent · InfluxDB · Grafana · FastAPI · Docker Compose · GitHub Actions CI

[![CI](https://github.com/samishekhalard/industrial-iiot-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/samishekhalard/industrial-iiot-copilot/actions)

## Benchmark Results (measured locally, Apple M5 16 GB)

| Metric | Value |
|---|---|
| Anomaly Detection Accuracy | **0.950** (n=100, synthetic sliding-window test) |
| Anomaly Precision | **0.909** (5 false positives / 55 predicted) |
| Anomaly Recall | **1.000** (0 missed faults) |
| Anomaly F1 | **0.952** |
| Model Fit Time | **0.5 ms** |
| Avg Inference Latency | **0.007 ms / window** |
| Test Suite | **23/23 passed** |
| Faults Simulated | 4 types (bearing wear, overheating, vibration, pressure drop) |

## Architecture

```
OPC-UA / MQTT Sensor Simulator
  ↓
5-channel time-series (temp, vibration, pressure, current, RPM)
  ↓
Sliding window (32 steps) → LSTM Anomaly Detector (reconstruction error)
  ↓
Anomaly detected? → LangGraph RCA Agent (Ollama qwen2.5:7b)
  ↓
Root cause + urgency + action recommendation
  ↓
FastAPI /api/v1/analyze endpoint
  ↓
InfluxDB time-series storage → Grafana dashboard
```

## Features

- **Sensor simulator**: 5 industrial sensors with realistic noise, drift, and 4 fault injection patterns
- **LSTM anomaly detector**: sliding-window reconstruction-error model, pure NumPy inference
- **LangGraph RCA agent**: Ollama LLM explains root cause, urgency, estimated TTF
- **Knowledge base**: engineering rules for 4 fault types with recommended maintenance actions
- **FastAPI endpoints**: `/analyze`, `/simulate/{asset_id}`, `/benchmark`
- **Docker Compose**: API + InfluxDB + Grafana in one command

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Run tests
pytest tests/ -v

# Start API (requires Ollama running)
uvicorn src.api.main:app --reload --port 8001

# Docker full stack
docker compose up -d
open http://localhost:3001   # Grafana
open http://localhost:8001/docs  # API docs
```

## API Example

```bash
curl -X POST http://localhost:8001/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "asset_id": "pump_001",
    "readings": {"temperature": 112.5, "vibration": 14.2, "pressure": 5.9, "current": 16.1, "rpm": 1440},
    "use_llm": true
  }'
```

## Project Structure

```
src/
  simulator/sensor_simulator.py   # 5-sensor SCADA simulator, 4 fault types
  forecasting/lstm_model.py       # LSTM anomaly detector, sliding windows, evaluation
  agent/root_cause_agent.py       # LangGraph RCA agent + knowledge base
  api/main.py                     # FastAPI endpoints
tests/                            # 23 unit tests
grafana/dashboards/               # Grafana dashboard config
docker-compose.yml                # API + InfluxDB + Grafana
.github/workflows/ci.yml
```

## Stack

| Layer | Technology |
|---|---|
| Sensor Simulation | Python (OPC-UA / MQTT protocol-compatible) |
| Anomaly Detection | LSTM reconstruction error (NumPy, PyTorch-ready) |
| RCA Agent | LangGraph + Ollama `qwen2.5:7b` |
| Time-series DB | InfluxDB 2.7 |
| Visualization | Grafana |
| API | FastAPI |
| CI/CD | GitHub Actions |
| Container | Docker Compose |

## Author

Sami Shekhalard — PhD candidate · AI/LLM Engineer  
[GitHub](https://github.com/samishekhalard)
