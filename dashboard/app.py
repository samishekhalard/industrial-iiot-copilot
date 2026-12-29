"""Streamlit dashboard — Industrial IIoT Copilot."""

import asyncio
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.simulator.sensor_simulator import (  # noqa: E402
    FaultType,
    SENSOR_CONFIGS,
    generate_sequence,
    readings_to_numpy,
)
from src.forecasting.lstm_model import LSTMConfig, SimpleLSTMAnomalyDetector  # noqa: E402
from src.agent.root_cause_agent import AnomalyEvent, analyze_anomaly, rule_based_rca  # noqa: E402

SENSORS = list(SENSOR_CONFIGS.keys())  # temperature, vibration, pressure, current, rpm
SENSOR_COLORS = {
    "temperature": "#f87171",
    "vibration": "#fb923c",
    "pressure": "#38bdf8",
    "current": "#a78bfa",
    "rpm": "#34d399",
}
FAULT_LABELS = {
    "none": "None (normal operation)",
    "bearing_wear": "Bearing Wear",
    "overheating": "Overheating",
    "vibration": "Vibration / Imbalance",
    "pressure_drop": "Pressure Drop",
}

st.set_page_config(
    page_title="IIoT Copilot", layout="wide", page_icon="⚙️",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .alert-crit { background:#450a0a; border:1px solid #f87171; border-radius:8px; padding:12px 16px; }
    .alert-high { background:#3f1f00; border:1px solid #fb923c; border-radius:8px; padding:12px 16px; }
    .alert-med  { background:#1c1f00; border:1px solid #fde68a; border-radius:8px; padding:12px 16px; }
    .alert-ok   { background:#0a2010; border:1px solid #34d399; border-radius:8px; padding:12px 16px; }
    .pill       { display:inline-block; padding:2px 8px; border-radius:12px; font-size:0.8rem; font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ───────────────────────────────────────────────
# Sidebar — Simulation Controls
# ───────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ IIoT Copilot")
    st.caption("SCADA Telemetry Simulator + LSTM Anomaly Detection + LangGraph RCA")
    st.divider()

    asset_id = st.selectbox(
        "Asset",
        ["PUMP-A1", "PUMP-B2", "MOTOR-C3", "COMPRESSOR-D4"],
        index=0,
    )
    n_steps = st.slider("Simulation steps", min_value=50, max_value=300, value=120, step=10)
    fault_key = st.selectbox(
        "Inject fault",
        list(FAULT_LABELS.keys()),
        format_func=lambda k: FAULT_LABELS[k],
    )
    fault_start = st.slider(
        "Fault starts at step",
        min_value=0, max_value=n_steps - 1,
        value=min(60, n_steps // 2),
        disabled=(fault_key == "none"),
    )
    seed = st.number_input("Random seed", value=42, min_value=0, max_value=9999, step=1)
    run_btn = st.button("▶ Run Simulation", type="primary", use_container_width=True)
    st.divider()
    st.caption("LSTM Anomaly Detector")
    threshold_k = st.slider("Threshold σ multiplier (k)", 1.0, 5.0, 3.0, 0.5)

# ───────────────────────────────────────────────
# State
# ───────────────────────────────────────────────
if "sim_data" not in st.session_state:
    st.session_state["sim_data"] = None

# ───────────────────────────────────────────────
# Main area
# ───────────────────────────────────────────────
st.title("⚙️ Industrial IIoT Copilot")
st.caption("Real-time sensor simulation · LSTM anomaly detection · LangGraph root-cause analysis")

if run_btn:
    fault_enum = FaultType(fault_key)
    with st.spinner(f"Simulating {n_steps} steps for {asset_id}…"):
        readings = generate_sequence(
            sensor_ids=SENSORS,
            asset_id=asset_id,
            n_steps=n_steps,
            fault=fault_enum,
            fault_start=fault_start if fault_key != "none" else None,
            seed=int(seed),
        )
    st.session_state["sim_data"] = {
        "readings": readings,
        "asset_id": asset_id,
        "fault_key": fault_key,
        "fault_start": fault_start,
        "n_steps": n_steps,
        "threshold_k": threshold_k,
    }
    st.success(f"Generated {len(readings)} readings across {len(SENSORS)} sensors.")

if st.session_state["sim_data"] is None:
    st.info("👈 Configure the simulation in the sidebar and click **Run Simulation** to begin.")
    st.markdown(
        """
        **Features:**
        - 5 industrial sensor channels: temperature, vibration, pressure, current, RPM
        - Fault injection: bearing wear, overheating, vibration, pressure drop
        - LSTM autoencoder anomaly detection (NumPy inference, threshold-based)
        - Rule-based root cause analysis with fault knowledge base
        - Optional LLM analysis via Ollama (qwen2.5:7b)
        """
    )
    st.stop()

sim = st.session_state["sim_data"]
readings = sim["readings"]
asset_id = sim["asset_id"]
fault_key = sim["fault_key"]
n_steps = sim["n_steps"]

# ───────────────────────────────────────────────
# Section 1 — Sensor Charts
# ───────────────────────────────────────────────
st.header("📈 Sensor Time-Series")

try:
    import plotly.graph_objects as go  # type: ignore
    from plotly.subplots import make_subplots  # type: ignore

    fig = make_subplots(
        rows=len(SENSORS), cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=[f"{s.capitalize()} ({SENSOR_CONFIGS[s].unit})" for s in SENSORS],
    )

    for row_idx, sid in enumerate(SENSORS, start=1):
        vals = [r.value for r in readings if r.sensor_id == sid]
        anom = [r.is_anomaly for r in readings if r.sensor_id == sid]
        x = list(range(len(vals)))

        fig.add_trace(
            go.Scatter(x=x, y=vals, name=sid, line=dict(color=SENSOR_COLORS[sid], width=1.5), showlegend=True),
            row=row_idx, col=1,
        )
        anom_x = [i for i, a in zip(x, anom) if a]
        anom_y = [vals[i] for i in anom_x]
        if anom_x:
            fig.add_trace(
                go.Scatter(
                    x=anom_x, y=anom_y,
                    mode="markers",
                    marker=dict(color="#f87171", size=4, symbol="circle"),
                    name=f"{sid} anomaly",
                    showlegend=False,
                ),
                row=row_idx, col=1,
            )
        if fault_key != "none":
            fig.add_vline(
                x=sim["fault_start"], line_width=1, line_dash="dash", line_color="#fb923c",
                row=row_idx, col=1,
            )

    fig.update_layout(
        height=120 * len(SENSORS),
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font_color="#e2e8f0", showlegend=True,
        legend=dict(bgcolor="#1e293b", bordercolor="#334155"),
        margin=dict(t=30, b=20, l=0, r=0),
    )
    for i in range(1, len(SENSORS) + 1):
        fig.update_xaxes(gridcolor="#1e293b", row=i, col=1)
        fig.update_yaxes(gridcolor="#1e293b", row=i, col=1)

    st.plotly_chart(fig, use_container_width=True)

    if fault_key != "none":
        st.caption(
            f"🟠 Dashed orange line = fault injection point (step {sim['fault_start']}) · "
            f"🔴 Red dots = anomalous readings"
        )

except ImportError:
    for sid in SENSORS:
        vals = [r.value for r in readings if r.sensor_id == sid]
        st.line_chart({f"{sid} ({SENSOR_CONFIGS[sid].unit})": vals})

# ───────────────────────────────────────────────
# Section 2 — Anomaly Detection
# ───────────────────────────────────────────────
st.header("🔍 LSTM Anomaly Detection")

cfg = LSTMConfig(input_size=len(SENSORS), seq_len=32, threshold_k=threshold_k)
detector = SimpleLSTMAnomalyDetector(cfg)

all_arrays: Dict[str, np.ndarray] = {
    sid: readings_to_numpy(readings, sid) for sid in SENSORS
}
multi_channel = np.stack([all_arrays[s] for s in SENSORS], axis=-1)

windows = SimpleLSTMAnomalyDetector.sliding_windows(multi_channel, cfg.seq_len, stride=4)
if len(windows) < 2:
    st.warning("Not enough steps to run LSTM detection. Use at least 50 steps.")
    st.stop()

n_train = max(1, len(windows) // 2)
train_windows = windows[:n_train]
test_windows = windows[n_train:]

detector.fit(train_windows)

results = [detector.predict(w) for w in test_windows]
anom_flags = [r.is_anomaly for r in results]
errors = [r.reconstruction_error for r in results]
threshold_val = results[0].threshold if results else 0

n_anomalies = sum(anom_flags)
anom_rate = n_anomalies / len(results) if results else 0

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Windows tested", len(results))
col_b.metric("Anomaly windows", n_anomalies)
col_c.metric("Anomaly rate", f"{anom_rate:.1%}")
col_d.metric("Threshold (k={:.1f}σ)".format(threshold_k), f"{threshold_val:.5f}")

try:
    import plotly.graph_objects as go  # type: ignore

    x_err = list(range(len(errors)))
    fig_e = go.Figure()
    fig_e.add_trace(go.Scatter(
        x=x_err, y=errors,
        mode="lines",
        name="Reconstruction error",
        line=dict(color="#38bdf8", width=1.5),
    ))
    fig_e.add_hline(y=threshold_val, line_dash="dot", line_color="#f87171",
                    annotation_text=f"threshold={threshold_val:.5f}", annotation_font_color="#f87171")
    anom_x2 = [i for i, a in zip(x_err, anom_flags) if a]
    anom_y2 = [errors[i] for i in anom_x2]
    if anom_x2:
        fig_e.add_trace(go.Scatter(
            x=anom_x2, y=anom_y2,
            mode="markers", name="Anomaly",
            marker=dict(color="#f87171", size=6),
        ))
    fig_e.update_layout(
        paper_bgcolor="#0f172a", plot_bgcolor="#0f172a",
        font_color="#e2e8f0", height=200,
        margin=dict(t=10, b=10, l=0, r=0),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b"),
    )
    st.plotly_chart(fig_e, use_container_width=True)
except ImportError:
    st.line_chart({"Reconstruction error": errors})

# ───────────────────────────────────────────────
# Section 3 — Root Cause Analysis
# ───────────────────────────────────────────────
st.header("🤖 Root Cause Analysis")

last_window = test_windows[-1] if test_windows else train_windows[-1]
last_result = detector.predict(last_window)
sensor_readings_dict = {s: float(last_window[-1][i]) for i, s in enumerate(SENSORS)}

event = AnomalyEvent(
    asset_id=asset_id,
    fault_type=last_result.predicted_fault,
    confidence=last_result.confidence,
    sensor_readings=sensor_readings_dict,
    reconstruction_error=last_result.reconstruction_error,
)

rca = rule_based_rca(event)
urgency = rca["urgency"]
urgency_cls = {
    "CRITICAL": "alert-crit",
    "HIGH": "alert-high",
    "MEDIUM": "alert-med",
    "LOW": "alert-ok",
}.get(urgency, "alert-ok")

urgency_emoji = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}.get(urgency, "⚪")

st.markdown(
    f"""
    <div class="{urgency_cls}">
    <strong>{urgency_emoji} {urgency} — {rca['fault_type']}</strong><br/>
    <em>Asset: {asset_id} · Confidence: {rca['confidence']:.1%} · Recon error: {last_result.reconstruction_error:.5f}</em>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("")

col_rca1, col_rca2 = st.columns([1, 1])
with col_rca1:
    st.markdown("**Rule-based findings**")
    if rca.get("triggered_rules"):
        for rule in rca["triggered_rules"]:
            st.markdown(f"- ⚠️ {rule}")
    else:
        st.markdown("- ✅ No threshold violations detected")

    st.markdown(f"**Root cause:** {rca['root_cause']}")
    st.markdown(f"**Recommended action:** {rca['recommended_action']}")

with col_rca2:
    st.markdown("**Last sensor readings (step −1)**")
    for sname, sval in sensor_readings_dict.items():
        cfg_s = SENSOR_CONFIGS[sname]
        pct = (sval - cfg_s.min_val) / max(cfg_s.max_val - cfg_s.min_val, 1e-6)
        bar_w = int(pct * 100)
        bar_color = "#f87171" if sval > cfg_s.nominal + 2 * cfg_s.std_dev else "#38bdf8"
        st.markdown(
            f"<div style='margin-bottom:6px'>"
            f"<span style='color:#94a3b8;font-size:0.8rem;width:90px;display:inline-block'>{sname}</span>"
            f"<span style='color:#e2e8f0;font-weight:600'>{sval:.2f} {cfg_s.unit}</span>"
            f"<div style='background:#1e293b;border-radius:4px;height:5px;margin-top:3px'>"
            f"<div style='background:{bar_color};width:{bar_w}%;height:100%;border-radius:4px'></div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

# Optional LLM analysis
st.divider()
st.markdown("**🧠 LLM Root-Cause Analysis (Ollama required)**")
llm_btn = st.button("Run LLM Analysis", help="Requires Ollama running locally on port 11434 with qwen2.5:7b")

if llm_btn:
    with st.spinner("Calling Ollama qwen2.5:7b for detailed RCA…"):
        try:
            llm_result = asyncio.run(analyze_anomaly(event))
            st.markdown(f"**{llm_result['fault_type']} — {llm_result['urgency']}**")
            st.info(llm_result["llm_explanation"])
        except Exception as e:
            st.warning(f"LLM unavailable: {e}\n\nFalling back to rule-based analysis only.")

st.divider()
st.caption("Industrial IIoT Copilot · samishekhalard · github.com/samishekhalard/industrial-iiot-copilot")
