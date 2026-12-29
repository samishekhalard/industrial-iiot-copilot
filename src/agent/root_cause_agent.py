"""
LangGraph-based Root Cause Analysis agent.

Takes anomaly signals + recent sensor readings and generates
a human-readable explanation + recommended action using Ollama.
"""

from typing import TypedDict, Dict, Any, Optional, List
from dataclasses import dataclass
import httpx

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5:7b"

FAULT_KNOWLEDGE = {
    "BEARING_WEAR": {
        "symptoms": "Increased vibration, elevated current draw, slight RPM drop, rising temperature",
        "root_cause": "Mechanical wear on bearing surfaces due to lubrication failure or overloading",
        "action": "Schedule bearing replacement within 72 hours. Apply emergency lubrication. Reduce load by 20%.",
        "urgency": "HIGH",
    },
    "OVERHEATING": {
        "symptoms": "Temperature > 110°C, elevated current, possible RPM instability",
        "root_cause": "Cooling system failure, blocked ventilation, or electrical fault",
        "action": "Immediate shutdown for inspection. Check cooling fans and thermal protection. Inspect windings.",
        "urgency": "CRITICAL",
    },
    "VIBRATION": {
        "symptoms": "Vibration amplitude > 10 mm/s, possible RPM fluctuation",
        "root_cause": "Imbalance, misalignment, or structural resonance",
        "action": "Balance check and shaft alignment within 24 hours. Inspect mounting bolts.",
        "urgency": "HIGH",
    },
    "PRESSURE_DROP": {
        "symptoms": "Pressure below 4 bar, possible flow reduction",
        "root_cause": "Pump wear, pipe leak, valve failure, or filter clogging",
        "action": "Inspect pump seals, check pipeline for leaks, verify valve positions.",
        "urgency": "MEDIUM",
    },
    "NONE": {
        "symptoms": "No anomaly detected",
        "root_cause": "Normal operation",
        "action": "Continue monitoring",
        "urgency": "LOW",
    },
}


@dataclass
class AnomalyEvent:
    asset_id: str
    fault_type: str
    confidence: float
    sensor_readings: Dict[str, float]
    reconstruction_error: float


async def call_llm(prompt: str) -> str:
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            r = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 256},
                },
            )
            r.raise_for_status()
            return r.json().get("response", "").strip()
        except Exception as e:
            return f"[LLM unavailable: {e}]"


def build_rca_prompt(event: AnomalyEvent) -> str:
    kb = FAULT_KNOWLEDGE.get(event.fault_type, FAULT_KNOWLEDGE["NONE"])
    readings_str = "\n".join(
        f"  {k}: {v}" for k, v in event.sensor_readings.items()
    )
    return f"""You are an industrial maintenance AI copilot.

Asset: {event.asset_id}
Detected Fault: {event.fault_type} (confidence: {event.confidence:.1%})
Reconstruction Error: {event.reconstruction_error:.4f}

Current Sensor Readings:
{readings_str}

Knowledge Base:
- Typical symptoms: {kb['symptoms']}
- Root cause: {kb['root_cause']}
- Recommended action: {kb['action']}
- Urgency: {kb['urgency']}

Provide a concise root cause analysis (3-4 sentences) explaining:
1. What is likely failing and why
2. The immediate recommended action
3. Estimated time to failure if unaddressed

Be specific to the sensor values above."""


async def analyze_anomaly(event: AnomalyEvent) -> Dict[str, Any]:
    kb = FAULT_KNOWLEDGE.get(event.fault_type, FAULT_KNOWLEDGE["NONE"])
    prompt = build_rca_prompt(event)
    explanation = await call_llm(prompt)

    return {
        "asset_id": event.asset_id,
        "fault_type": event.fault_type,
        "urgency": kb["urgency"],
        "confidence": event.confidence,
        "recommended_action": kb["action"],
        "llm_explanation": explanation,
        "sensor_readings": event.sensor_readings,
    }


def rule_based_rca(event: AnomalyEvent) -> Dict[str, Any]:
    kb = FAULT_KNOWLEDGE.get(event.fault_type, FAULT_KNOWLEDGE["NONE"])
    readings = event.sensor_readings
    details = []

    temp = readings.get("temperature", 75.0)
    vib = readings.get("vibration", 2.5)
    press = readings.get("pressure", 6.0)
    current = readings.get("current", 12.5)

    if temp > 100:
        details.append(f"Temperature {temp}°C exceeds safe threshold (100°C)")
    if vib > 8:
        details.append(f"Vibration {vib} mm/s exceeds safe limit (8 mm/s)")
    if press < 4:
        details.append(f"Pressure {press} bar below minimum (4 bar)")
    if current > 18:
        details.append(f"Current {current}A exceeds nominal by >{(current-12.5)/12.5*100:.0f}%")

    return {
        "asset_id": event.asset_id,
        "fault_type": event.fault_type,
        "urgency": kb["urgency"],
        "confidence": event.confidence,
        "recommended_action": kb["action"],
        "triggered_rules": details,
        "root_cause": kb["root_cause"],
    }
