"""
SCADA/IIoT sensor data simulator.

Generates realistic industrial sensor time-series with:
- Normal operating envelope with Gaussian noise
- Injected fault patterns (bearing wear, overheating, vibration)
- OPC UA + MQTT compatible data format
"""

import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum


class FaultType(str, Enum):
    NONE = "none"
    BEARING_WEAR = "bearing_wear"
    OVERHEATING = "overheating"
    VIBRATION = "vibration"
    PRESSURE_DROP = "pressure_drop"


@dataclass
class SensorConfig:
    name: str
    unit: str
    nominal: float
    std_dev: float
    min_val: float
    max_val: float
    fault_delta: Dict[str, float] = field(default_factory=dict)


@dataclass
class SensorReading:
    timestamp: float
    sensor_id: str
    value: float
    unit: str
    fault_type: str
    is_anomaly: bool
    asset_id: str


SENSOR_CONFIGS = {
    "temperature": SensorConfig(
        name="temperature", unit="°C",
        nominal=75.0, std_dev=1.5,
        min_val=20.0, max_val=150.0,
        fault_delta={FaultType.OVERHEATING: 35.0, FaultType.BEARING_WEAR: 10.0},
    ),
    "vibration": SensorConfig(
        name="vibration", unit="mm/s",
        nominal=2.5, std_dev=0.3,
        min_val=0.0, max_val=50.0,
        fault_delta={FaultType.VIBRATION: 15.0, FaultType.BEARING_WEAR: 8.0},
    ),
    "pressure": SensorConfig(
        name="pressure", unit="bar",
        nominal=6.0, std_dev=0.1,
        min_val=0.0, max_val=15.0,
        fault_delta={FaultType.PRESSURE_DROP: -2.5},
    ),
    "current": SensorConfig(
        name="current", unit="A",
        nominal=12.5, std_dev=0.5,
        min_val=0.0, max_val=50.0,
        fault_delta={FaultType.BEARING_WEAR: 3.0, FaultType.OVERHEATING: 2.5},
    ),
    "rpm": SensorConfig(
        name="rpm", unit="RPM",
        nominal=1480.0, std_dev=10.0,
        min_val=0.0, max_val=3000.0,
        fault_delta={FaultType.BEARING_WEAR: -40.0, FaultType.VIBRATION: 15.0},
    ),
}


def _add_drift(value: float, t: float, amplitude: float = 0.5, period: float = 3600.0) -> float:
    return value + amplitude * math.sin(2 * math.pi * t / period)


def generate_reading(
    sensor_id: str,
    asset_id: str,
    fault: FaultType = FaultType.NONE,
    t: Optional[float] = None,
    rng: Optional[random.Random] = None,
) -> SensorReading:
    if rng is None:
        rng = random.Random()
    t = t or time.time()

    cfg = SENSOR_CONFIGS.get(sensor_id)
    if cfg is None:
        raise ValueError(f"Unknown sensor_id: {sensor_id}")

    value = _add_drift(cfg.nominal, t) + rng.gauss(0, cfg.std_dev)
    value += cfg.fault_delta.get(fault, 0.0)

    if fault == FaultType.BEARING_WEAR:
        wear_noise = rng.gauss(0, cfg.std_dev * 2)
        value += wear_noise

    value = max(cfg.min_val, min(cfg.max_val, value))
    is_anomaly = fault != FaultType.NONE

    return SensorReading(
        timestamp=t,
        sensor_id=sensor_id,
        value=round(value, 3),
        unit=cfg.unit,
        fault_type=fault.value,
        is_anomaly=is_anomaly,
        asset_id=asset_id,
    )


def generate_sequence(
    sensor_ids: List[str],
    asset_id: str,
    n_steps: int,
    fault: FaultType = FaultType.NONE,
    fault_start: int = None,
    dt: float = 1.0,
    seed: int = 42,
) -> List[SensorReading]:
    rng = random.Random(seed)
    t0 = 1700000000.0
    readings = []

    for i in range(n_steps):
        t = t0 + i * dt
        active_fault = FaultType.NONE
        if fault_start is not None and i >= fault_start:
            active_fault = fault

        for sid in sensor_ids:
            readings.append(generate_reading(sid, asset_id, active_fault, t, rng))

    return readings


def readings_to_numpy(readings: List[SensorReading], sensor_id: str):
    import numpy as np
    vals = [r.value for r in readings if r.sensor_id == sensor_id]
    return np.array(vals, dtype=np.float32)
