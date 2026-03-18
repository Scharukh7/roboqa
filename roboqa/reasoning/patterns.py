"""
Pattern Analyzer — Detects trends, spikes, and anomalies in defect history.

This runs on every inspection cycle and feeds context to the reasoning engine.
Pure math, no LLM needed.
"""

import numpy as np
from typing import Optional


class PatternAnalyzer:
    """
    Analyzes temporal patterns in inspection data.
    Detects: trends (increasing/decreasing/stable), spikes, drift.
    """

    def analyze(
        self,
        current_score: float,
        recent_scores: list[float],
        defect_count_recent: int,
        total_inspections: int,
    ) -> dict:
        """
        Analyze patterns in recent inspection history.

        Returns context dict for the reasoning engine:
            trend: "increasing" | "decreasing" | "stable"
            is_spike: bool
            avg_score: float
            std_score: float
            defect_rate_recent: float
            zscore: float (how unusual is the current score)
        """
        if len(recent_scores) < 5:
            return {
                "trend": "stable",
                "is_spike": False,
                "avg_score": current_score,
                "std_score": 0.0,
                "defect_rate_recent": 0.0,
                "zscore": 0.0,
            }

        scores = np.array(recent_scores)
        avg = float(np.mean(scores))
        std = float(np.std(scores))
        n = len(scores)

        # Z-score of current observation
        zscore = (current_score - avg) / std if std > 0.001 else 0.0

        # Spike detection: current score > 3 standard deviations above mean
        is_spike = zscore > 3.0

        # Trend detection using linear regression slope
        trend = self._detect_trend(scores)

        # Defect rate in recent window
        defect_rate = defect_count_recent / max(n, 1)

        return {
            "trend": trend,
            "is_spike": is_spike,
            "avg_score": avg,
            "std_score": std,
            "defect_rate_recent": defect_rate,
            "zscore": zscore,
        }

    def _detect_trend(self, scores: np.ndarray) -> str:
        """Detect trend direction using simple linear regression."""
        n = len(scores)
        if n < 10:
            return "stable"

        # Use the last 30 scores for trend detection
        window = scores[-30:]
        x = np.arange(len(window), dtype=np.float64)
        y = np.array(window, dtype=np.float64)

        # Slope via least squares
        x_mean, y_mean = np.mean(x), np.mean(y)
        slope = np.sum((x - x_mean) * (y - y_mean)) / (np.sum((x - x_mean) ** 2) + 1e-10)

        # A slope of 0.005 per step means +0.15 over 30 steps — meaningful
        if slope > 0.003:
            return "increasing"
        elif slope < -0.003:
            return "decreasing"
        return "stable"
