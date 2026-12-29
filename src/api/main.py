from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional
import asyncio

from src.simulator.sensor_simulator import (
    generate_sequence, FaultType, readings_to_numpy, SENSOR_CONFIGS
)
from src.forecasting.lstm_model import SimpleLSTMAnomalyDetector, LSTMConfig
from src.agent.root_cause_agent import AnomalyEvent, analyze_anomaly, rule_based_rca

app = FastAPI(
    title="Industrial IIoT Copilot",
    version="1.0.0",
    description="SCADA/IIoT Predictive Maintenance & LLM Root Cause Analysis",
)

_model: Optional[SimpleLSTMAnomalyDetector] = None


def get_model() -> SimpleLSTMAnomalyDetector:
    global _model
    if _model is None:
        config = LSTMConfig(input_size=5, hidden_size=64, seq_len=32)
        _model = SimpleLSTMAnomalyDetector(config)
        normal_data = generate_sequence(
            list(SENSOR_CONFIGS.keys()), "asset_001", n_steps=200, fault=FaultType.NONE, seed=0
        )
        import numpy as np
        matrix = np.column_stack([
            readings_to_numpy(normal_data, s) for s in SENSOR_CONFIGS.keys()
        ])
        windows = SimpleLSTMAnomalyDetector.sliding_windows(matrix, 32, stride=4)
        _model.fit(windows)
    return _model


class SensorDataRequest(BaseModel):
    asset_id: str
    readings: Dict[str, float]
    use_llm: bool = False


class AnomalyResponse(BaseModel):
    asset_id: str
    fault_type: str
    is_anomaly: bool
    confidence: float
    urgency: str
    recommended_action: str
    explanation: str


@app.get("/health")
def health():
    return {"status": "healthy", "version": "1.0.0"}


@app.post("/api/v1/analyze", response_model=AnomalyResponse)
async def analyze_sensor_data(req: SensorDataRequest):
    import numpy as np
    model = get_model()

    readings = {
        k: req.readings.get(k, SENSOR_CONFIGS[k].nominal)
        for k in SENSOR_CONFIGS
    }
    sequence = np.array(list(readings.values()), dtype=np.float32).reshape(1, -1)
    sequence = np.tile(sequence, (32, 1))

    result = model.predict(sequence)
    event = AnomalyEvent(
        asset_id=req.asset_id,
        fault_type=result.predicted_fault if result.is_anomaly else "NONE",
        confidence=result.confidence,
        sensor_readings=req.readings,
        reconstruction_error=result.reconstruction_error,
    )

    if req.use_llm and result.is_anomaly:
        rca = await analyze_anomaly(event)
        explanation = rca.get("llm_explanation", rca.get("root_cause", ""))
        urgency = rca.get("urgency", "LOW")
        action = rca.get("recommended_action", "Monitor")
    else:
        rca = rule_based_rca(event)
        explanation = rca.get("root_cause", "Normal operation")
        urgency = rca.get("urgency", "LOW")
        action = rca.get("recommended_action", "Continue monitoring")

    return AnomalyResponse(
        asset_id=req.asset_id,
        fault_type=event.fault_type,
        is_anomaly=result.is_anomaly,
        confidence=result.confidence,
        urgency=urgency,
        recommended_action=action,
        explanation=explanation,
    )


@app.get("/api/v1/simulate/{asset_id}")
def simulate_asset(
    asset_id: str,
    n_steps: int = 100,
    fault: str = "none",
    fault_start: int = 50,
):
    try:
        fault_type = FaultType(fault)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unknown fault: {fault}")

    readings = generate_sequence(
        list(SENSOR_CONFIGS.keys()),
        asset_id,
        n_steps=n_steps,
        fault=fault_type,
        fault_start=fault_start,
        seed=42,
    )
    grouped: Dict[str, List] = {s: [] for s in SENSOR_CONFIGS}
    for r in readings:
        grouped[r.sensor_id].append({
            "timestamp": r.timestamp,
            "value": r.value,
            "is_anomaly": r.is_anomaly,
        })

    return {"asset_id": asset_id, "fault": fault, "sensors": grouped}


@app.get("/api/v1/benchmark")
def run_model_benchmark():
    import numpy as np
    model = get_model()

    normal_seq = generate_sequence(
        list(SENSOR_CONFIGS.keys()), "bench", n_steps=120, fault=FaultType.NONE, seed=1
    )
    fault_seq = generate_sequence(
        list(SENSOR_CONFIGS.keys()), "bench", n_steps=120,
        fault=FaultType.BEARING_WEAR, fault_start=60, seed=2
    )

    all_data = normal_seq + fault_seq
    import numpy as np
    mat = np.column_stack([
        readings_to_numpy(all_data, s) for s in SENSOR_CONFIGS.keys()
    ])
    windows = SimpleLSTMAnomalyDetector.sliding_windows(mat[:120], 32, stride=4)
    labels = [False] * len(windows)
    fault_windows = SimpleLSTMAnomalyDetector.sliding_windows(mat[90:], 32, stride=4)
    labels += [True] * len(fault_windows)
    all_windows = windows + fault_windows

    metrics = model.evaluate(all_windows, labels)
    return {"benchmark": metrics, "model": "SimpleLSTMAnomalyDetector", "seq_len": 32}
