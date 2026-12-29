import pytest

from src.simulator.sensor_simulator import (
    SENSOR_CONFIGS,
    FaultType,
    generate_reading,
    generate_sequence,
    readings_to_numpy,
)


def test_generate_reading_nominal():
    r = generate_reading("temperature", "asset_001", FaultType.NONE, t=1700000000.0)
    assert r.sensor_id == "temperature"
    assert r.asset_id == "asset_001"
    assert r.is_anomaly is False
    assert r.fault_type == "none"
    assert 20.0 <= r.value <= 150.0


def test_generate_reading_overheating():
    r = generate_reading("temperature", "asset_001", FaultType.OVERHEATING, t=1700000000.0)
    assert r.is_anomaly is True
    assert r.fault_type == "overheating"
    assert r.value > 90.0


def test_generate_reading_all_sensors():
    for sensor_id in SENSOR_CONFIGS:
        r = generate_reading(sensor_id, "asset_001", FaultType.NONE)
        assert r.sensor_id == sensor_id
        cfg = SENSOR_CONFIGS[sensor_id]
        assert cfg.min_val <= r.value <= cfg.max_val


def test_generate_reading_unknown_sensor():
    with pytest.raises(ValueError):
        generate_reading("unknown_sensor", "asset_001", FaultType.NONE)


def test_generate_sequence_length():
    seq = generate_sequence(["temperature"], "asset_001", n_steps=50, seed=0)
    assert len(seq) == 50


def test_generate_sequence_fault_start():
    seq = generate_sequence(
        ["temperature"], "asset_001", n_steps=100,
        fault=FaultType.OVERHEATING, fault_start=50, seed=0
    )
    normal_values = [r.value for r in seq[:50]]
    fault_values = [r.value for r in seq[50:]]
    assert max(fault_values) > max(normal_values)


def test_generate_sequence_deterministic():
    seq1 = generate_sequence(["temperature", "vibration"], "a1", n_steps=20, seed=42)
    seq2 = generate_sequence(["temperature", "vibration"], "a1", n_steps=20, seed=42)
    assert [r.value for r in seq1] == [r.value for r in seq2]


def test_readings_to_numpy():
    import numpy as np
    seq = generate_sequence(["temperature"], "a1", n_steps=50, seed=0)
    arr = readings_to_numpy(seq, "temperature")
    assert arr.dtype == np.float32
    assert len(arr) == 50
    assert all(20.0 <= v <= 150.0 for v in arr)


def test_fault_raises_values():
    for fault in [FaultType.BEARING_WEAR, FaultType.VIBRATION, FaultType.PRESSURE_DROP]:
        seq = generate_sequence(
            ["vibration", "temperature", "pressure"],
            "a1", n_steps=10, fault=fault, fault_start=0, seed=0
        )
        for r in seq:
            assert r.is_anomaly is True
