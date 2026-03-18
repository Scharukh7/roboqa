"""
Visualization Utilities — Heatmap overlays and annotated frames.
"""

import cv2
import numpy as np
from typing import Optional


def overlay_anomaly_map(
    frame: np.ndarray,
    anomaly_map: Optional[np.ndarray],
    alpha: float = 0.4,
) -> np.ndarray:
    """Overlay anomaly heatmap on the original frame."""
    if anomaly_map is None:
        return frame.copy()

    # Ensure anomaly map matches frame dimensions
    if anomaly_map.shape[:2] != frame.shape[:2]:
        anomaly_map = cv2.resize(anomaly_map, (frame.shape[1], frame.shape[0]))

    # Normalize to 0-255
    if anomaly_map.max() > 0:
        normalized = (anomaly_map / anomaly_map.max() * 255).astype(np.uint8)
    else:
        normalized = anomaly_map.astype(np.uint8)

    # Apply colormap (red = anomalous)
    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

    # Blend with original
    overlay = cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
    return overlay


def annotate_frame(
    frame: np.ndarray,
    anomaly_score: float,
    is_defective: bool,
    severity: str = "",
    decision: str = "",
    threshold: float = 0.5,
) -> np.ndarray:
    """Add inspection annotations to a frame."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    # Status bar at top
    bar_color = (0, 0, 200) if is_defective else (0, 180, 0)  # Red or green (BGR)
    cv2.rectangle(annotated, (0, 0), (w, 40), bar_color, -1)

    status = "DEFECT DETECTED" if is_defective else "PASS"
    cv2.putText(
        annotated, status,
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
    )

    # Score display
    score_text = f"Score: {anomaly_score:.3f} / {threshold:.3f}"
    cv2.putText(
        annotated, score_text,
        (w - 250, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
    )

    # Info bar at bottom
    if severity and is_defective:
        cv2.rectangle(annotated, (0, h - 35), (w, h), (40, 40, 40), -1)
        info = f"Severity: {severity.upper()}"
        if decision:
            info += f" | Action: {decision}"
        cv2.putText(
            annotated, info,
            (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
        )

    # Score bar (visual gauge)
    bar_x, bar_y, bar_w, bar_h = 10, 50, w - 20, 8
    cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    fill_w = int(bar_w * min(anomaly_score, 1.0))
    fill_color = (0, 0, 255) if anomaly_score > threshold else (0, 200, 0)
    cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_color, -1)
    # Threshold marker
    thresh_x = bar_x + int(bar_w * threshold)
    cv2.line(annotated, (thresh_x, bar_y - 3), (thresh_x, bar_y + bar_h + 3), (255, 255, 255), 2)

    return annotated
