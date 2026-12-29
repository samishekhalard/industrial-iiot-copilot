import pytest
from src.agent.root_cause_agent import AnomalyEvent, rule_based_rca, build_rca_prompt


def make_event(fault_type="BEARING_WEAR", confidence=0.85):
    return AnomalyEvent(
        asset_id="pump_001",
        fault_type=fault_type,
        confidence=confidence,
        sensor_readings={
            "temperature": 88.5,
            "vibration": 12.3,
            "pressure": 5.8,
            "current": 15.2,
            "rpm": 1440.0,
        },
        reconstruction_error=0.0045,
    )


def test_rule_based_rca_bearing_wear():
    event = make_event("BEARING_WEAR")
    result = rule_based_rca(event)
    assert result["asset_id"] == "pump_001"
    assert result["fault_type"] == "BEARING_WEAR"
    assert result["urgency"] in ("HIGH", "CRITICAL", "MEDIUM", "LOW")
    assert len(result["recommended_action"]) > 10


def test_rule_based_rca_overheating():
    event = make_event("OVERHEATING")
    event.sensor_readings["temperature"] = 115.0
    result = rule_based_rca(event)
    assert result["urgency"] == "CRITICAL"
    assert any("temperature" in r.lower() or "115" in r for r in result.get("triggered_rules", []))


def test_rule_based_rca_none():
    event = make_event("NONE", confidence=0.01)
    result = rule_based_rca(event)
    assert result["urgency"] == "LOW"


def test_build_rca_prompt_contains_key_info():
    event = make_event("BEARING_WEAR")
    prompt = build_rca_prompt(event)
    assert "pump_001" in prompt
    assert "BEARING_WEAR" in prompt
    assert "temperature" in prompt.lower() or "88.5" in prompt


def test_rule_based_rca_pressure_drop():
    event = make_event("PRESSURE_DROP")
    event.sensor_readings["pressure"] = 3.2
    result = rule_based_rca(event)
    assert result["fault_type"] == "PRESSURE_DROP"
    assert result["urgency"] == "MEDIUM"
    triggered = result.get("triggered_rules", [])
    assert any("pressure" in r.lower() for r in triggered)


def test_rule_based_rca_high_current():
    event = make_event("BEARING_WEAR")
    event.sensor_readings["current"] = 22.0
    result = rule_based_rca(event)
    triggered = result.get("triggered_rules", [])
    assert any("current" in r.lower() or "22" in r for r in triggered)


def test_rule_based_returns_recommendation():
    for fault in ["BEARING_WEAR", "OVERHEATING", "VIBRATION", "PRESSURE_DROP", "NONE"]:
        event = make_event(fault)
        result = rule_based_rca(event)
        assert "recommended_action" in result
        assert len(result["recommended_action"]) > 5
