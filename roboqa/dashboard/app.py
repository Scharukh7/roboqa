"""
RoboQA Dashboard — Real-time monitoring and control.
Run with: streamlit run roboqa/dashboard/app.py
"""

import time
from datetime import datetime
from collections import deque

import streamlit as st
import numpy as np
import plotly.graph_objects as go

from roboqa.config import AgentConfig, CameraConfig, DetectorConfig, ReasoningConfig
from roboqa.agent.core import RoboQAAgent
from roboqa.utils.visualization import overlay_anomaly_heatmap, annotate_frame

st.set_page_config(page_title="RoboQA Agent", page_icon="🔍", layout="wide")

if "agent" not in st.session_state:
    st.session_state.agent = None
    st.session_state.running = False
    st.session_state.results = deque(maxlen=500)
    st.session_state.scores = deque(maxlen=200)
    st.session_state.defect_count = 0
    st.session_state.total_count = 0
    st.session_state.last_result = None

with st.sidebar:
    st.title("🔍 RoboQA Agent")
    st.caption("AI-Powered Quality Inspection")
    st.divider()
    source = st.selectbox("Camera source", ["Demo (synthetic)", "Webcam", "Image directory"])
    threshold = st.slider("Detection threshold", 0.1, 0.9, 0.35, 0.05)
    part_type = st.text_input("Part type", value="metal_part")
    batch_id = st.text_input("Batch ID", value=f"BATCH-{datetime.now().strftime('%H%M')}")
    st.divider()
    c1, c2 = st.columns(2)
    start = c1.button("▶ Start", use_container_width=True, type="primary")
    stop = c2.button("⏹ Stop", use_container_width=True)

    if start and not st.session_state.running:
        src = {"Demo (synthetic)": "demo", "Webcam": "0", "Image directory": "demo"}
        cfg = AgentConfig(
            camera=CameraConfig(source=src[source], width=320, height=240),
            detector=DetectorConfig(confidence_threshold=threshold),
            reasoning=ReasoningConfig(use_rules_fallback=True),
        )
        cfg.part_type = part_type
        cfg.batch_id = batch_id
        cfg.inspection_interval = 0.4
        st.session_state.agent = RoboQAAgent(cfg)
        st.session_state.running = True
        st.session_state.results.clear()
        st.session_state.scores.clear()
        st.session_state.defect_count = 0
        st.session_state.total_count = 0

    if stop and st.session_state.running:
        if st.session_state.agent:
            st.session_state.agent.stop()
        st.session_state.running = False

    st.divider()
    if st.session_state.running:
        st.success("Agent running")
    else:
        st.info("Agent stopped")

if st.session_state.running and st.session_state.agent:
    result = st.session_state.agent.step()
    if result:
        st.session_state.total_count += 1
        st.session_state.scores.append(result.anomaly_score)
        st.session_state.last_result = result
        if result.is_defective:
            st.session_state.defect_count += 1
        st.session_state.results.append({
            "id": result.id, "time": result.timestamp.strftime("%H:%M:%S"),
            "score": round(result.anomaly_score, 3), "defective": result.is_defective,
            "severity": result.severity, "decision": result.decision,
            "reasoning": result.reasoning,
        })

m1, m2, m3, m4 = st.columns(4)
total = st.session_state.total_count
defects = st.session_state.defect_count
m1.metric("Total inspections", total)
m2.metric("Defects found", defects)
m3.metric("Defect rate", f"{defects / max(total, 1):.1%}")
ct = st.session_state.agent._adaptive_threshold if st.session_state.agent else threshold
m4.metric("Active threshold", f"{ct:.3f}")

left, right = st.columns(2)
with left:
    st.subheader("Live feed")
    r = st.session_state.last_result
    if r and r.frame is not None:
        import cv2
        frame = r.frame.copy()
        if r.is_defective and r.anomaly_map is not None:
            frame = overlay_anomaly_heatmap(frame, r.anomaly_map, 0.4)
        frame = annotate_frame(frame, r.anomaly_score, r.is_defective, r.severity, r.decision, ct)
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
        if r.is_defective:
            st.error(f"**{r.severity.upper()}**: {r.reasoning}")
            if r.root_cause_hypothesis:
                st.warning(f"**Possible cause**: {r.root_cause_hypothesis}")
    else:
        st.info("Start the agent to see the live feed.")

with right:
    st.subheader("Anomaly score trend")
    if st.session_state.scores:
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=list(st.session_state.scores), mode="lines",
            line=dict(color="#7F77DD", width=2), fill="tozeroy",
            fillcolor="rgba(127,119,221,0.1)"))
        fig.add_hline(y=ct, line_dash="dash", line_color="#E24B4A", annotation_text="Threshold")
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=10, b=20),
            yaxis_range=[0, 1], xaxis_title="Inspection #", yaxis_title="Score", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

st.subheader("Recent inspections")
if st.session_state.results:
    import pandas as pd
    df = pd.DataFrame(list(st.session_state.results)[-20:]).iloc[::-1]
    st.dataframe(df[["time", "score", "severity", "decision", "reasoning"]],
        use_container_width=True, hide_index=True)

    st.subheader("Submit feedback")
    ids = [r["id"] for r in list(st.session_state.results)[-10:] if r["defective"]]
    if ids:
        sel = st.selectbox("Inspection ID", ids)
        f1, f2 = st.columns(2)
        if f1.button("✓ Correct", use_container_width=True):
            st.session_state.agent.submit_feedback(sel, True)
            st.success("Feedback recorded")
        if f2.button("✗ False alarm", use_container_width=True):
            st.session_state.agent.submit_feedback(sel, False)
            st.info("Feedback recorded — threshold may adjust")

if st.session_state.running:
    time.sleep(0.5)
    st.rerun()
