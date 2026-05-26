"""
Streamlit real-time ADAS monitoring dashboard.
"""

import time
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import DASHBOARD_HISTORY_POINTS, SCENARIOS, SIMULATION_HZ
from database import (
    create_session,
    fetch_alerts,
    fetch_recent_sensor_events,
    init_database,
    log_alert,
    log_sensor_event,
)
from kalman_filter import DistanceKalmanFilter
from safety_logic import SafetyLogicEngine
from sensor_simulator import SensorReading, SensorSimulator
from validation import run_and_export


def _init_session_state() -> None:
    """Initialize Streamlit session state keys."""
    defaults = {
        "running": False,
        "session_id": None,
        "history": deque(maxlen=DASHBOARD_HISTORY_POINTS),
        "alerts_ui": deque(maxlen=50),
        "scenario": "highway",
        "failure_rate": 0.02,
        "kf": None,
        "safety": None,
        "sim": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reading_to_row(
    reading: SensorReading,
    fused_m: float,
    confidence: float,
) -> Dict:
    """Flatten reading + fusion for history deque."""
    return {
        "timestamp": reading.timestamp,
        "speed_kmh": reading.speed_kmh,
        "true_distance_m": reading.true_distance_m,
        "radar_distance_m": reading.radar_distance_m,
        "ultrasonic_distance_m": reading.ultrasonic_distance_m,
        "fused_distance_m": fused_m,
        "fusion_confidence": confidence,
        "lane_offset_m": reading.lane_offset_m,
        "ttc_s": reading.ttc_s,
        "object_detected": reading.object_detected,
        "blind_spot_object": reading.blind_spot_object,
    }


def _speed_gauge(speed_kmh: float) -> go.Figure:
    """Build Plotly indicator gauge for vehicle speed."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=speed_kmh,
            title={"text": "Speed (km/h)"},
            gauge={
                "axis": {"range": [0, 160]},
                "bar": {"color": "#1f77b4"},
                "steps": [
                    {"range": [0, 50], "color": "#e8f4ea"},
                    {"range": [50, 100], "color": "#fff4e0"},
                    {"range": [100, 160], "color": "#fde8e8"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 100,
                },
            },
        )
    )
    fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def _distance_chart(df: pd.DataFrame) -> go.Figure:
    """Plot raw vs fused distance over time."""
    fig = go.Figure()
    if df.empty:
        return fig
    x = list(range(len(df)))
    fig.add_trace(
        go.Scatter(x=x, y=df["true_distance_m"], name="Ground truth", line=dict(dash="dot"))
    )
    if "radar_distance_m" in df:
        fig.add_trace(go.Scatter(x=x, y=df["radar_distance_m"], name="Radar"))
    if "ultrasonic_distance_m" in df:
        fig.add_trace(go.Scatter(x=x, y=df["ultrasonic_distance_m"], name="Ultrasonic"))
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["fused_distance_m"],
            name="Fused (Kalman)",
            line=dict(width=3),
        )
    )
    fig.update_layout(
        title="Forward Distance: Raw vs Fused",
        xaxis_title="Sample",
        yaxis_title="Distance (m)",
        height=320,
        legend=dict(orientation="h"),
    )
    return fig


def _confidence_chart(df: pd.DataFrame) -> go.Figure:
    """Plot fusion confidence over time."""
    fig = go.Figure()
    if not df.empty and "fusion_confidence" in df:
        fig.add_trace(
            go.Scatter(
                y=df["fusion_confidence"],
                name="Fusion confidence",
                fill="tozeroy",
            )
        )
    fig.update_layout(
        title="Sensor Fusion Confidence",
        yaxis=dict(range=[0, 1]),
        height=220,
    )
    return fig


def _lane_chart(df: pd.DataFrame) -> go.Figure:
    """Plot lane offset."""
    fig = go.Figure()
    if not df.empty:
        fig.add_trace(go.Scatter(y=df["lane_offset_m"], name="Lane offset (m)"))
    fig.update_layout(title="Lane Offset (Camera)", height=220)
    return fig


def run_dashboard() -> None:
    """Main Streamlit application entry."""
    st.set_page_config(
        page_title="ADAS Monitoring",
        page_icon="🚗",
        layout="wide",
    )
    _init_session_state()
    init_database()

    st.title("Vehicle Safety Validation & ADAS Monitoring System")
    st.caption("Sensor fusion, safety logic, and real-time validation dashboard")

    with st.sidebar:
        st.header("Controls")
        scenario = st.selectbox(
            "Test scenario",
            list(SCENARIOS.keys()),
            format_func=lambda s: f"{s} — {SCENARIOS[s]['description']}",
        )
        failure_rate = st.slider(
            "Sensor failure rate",
            0.0,
            0.15,
            float(st.session_state.failure_rate),
            0.01,
        )
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("▶ Start", use_container_width=True):
                st.session_state.running = True
                st.session_state.scenario = scenario
                st.session_state.failure_rate = failure_rate
                st.session_state.session_id = create_session(scenario)
                st.session_state.history.clear()
                st.session_state.alerts_ui.clear()
                st.session_state.kf = DistanceKalmanFilter()
                st.session_state.kf.reset(SCENARIOS[scenario]["base_distance_m"])
                st.session_state.safety = SafetyLogicEngine()
                st.session_state.sim = SensorSimulator(
                    scenario=scenario,
                    failure_rate=failure_rate,
                )
                st.session_state.sim.reset()
        with col_b:
            if st.button("⏹ Stop", use_container_width=True):
                st.session_state.running = False

        st.divider()
        if st.button("Run validation suite", use_container_width=True):
            with st.spinner("Running automated tests..."):
                result = run_and_export()
            st.success(
                f"Validation {'PASSED' if result['overall_pass'] else 'FAILED'}\n\n"
                f"CSV: `{result['csv_path']}`\n\n"
                f"PDF: `{result['pdf_path']}`"
            )

    if st.session_state.running and st.session_state.sim:
        reading = st.session_state.sim.read()
        fusion = st.session_state.kf.update(
            reading.radar_distance_m,
            reading.ultrasonic_distance_m,
        )
        alerts = st.session_state.safety.evaluate(
            reading, fusion.fused_distance_m, fusion.confidence
        )
        row = _reading_to_row(reading, fusion.fused_distance_m, fusion.confidence)
        st.session_state.history.append(row)

        sid = st.session_state.session_id
        if sid:
            log_sensor_event(sid, {**row, "scenario": scenario})
            for a in alerts:
                log_alert(sid, a.alert_type, a.message, a.severity, a.extra)
                st.session_state.alerts_ui.appendleft(
                    {
                        "time": a.timestamp,
                        "type": a.alert_type,
                        "severity": a.severity,
                        "message": a.message,
                    }
                )

    df = pd.DataFrame(list(st.session_state.history))
    latest_speed = float(df["speed_kmh"].iloc[-1]) if not df.empty else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scenario", st.session_state.scenario)
    m2.metric("Status", "LIVE" if st.session_state.running else "STOPPED")
    m3.metric("Session", (st.session_state.session_id or "—")[:8] + "...")
    m4.metric("Samples", len(df))

    c1, c2 = st.columns([1, 2])
    with c1:
        st.plotly_chart(_speed_gauge(latest_speed), use_container_width=True)
    with c2:
        st.plotly_chart(_distance_chart(df), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(_confidence_chart(df), use_container_width=True)
    with c4:
        st.plotly_chart(_lane_chart(df), use_container_width=True)

    st.subheader("Active alerts")
    alerts_list: List[Dict] = list(st.session_state.alerts_ui)
    if alerts_list:
        st.dataframe(pd.DataFrame(alerts_list), use_container_width=True, hide_index=True)
    else:
        st.info("No alerts in current session.")

    if st.session_state.running:
        time.sleep(1.0 / SIMULATION_HZ)
        st.rerun()


if __name__ == "__main__":
    run_dashboard()
