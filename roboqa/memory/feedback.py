"""
Feedback Loop — Human-in-the-loop learning.

When a human reviews an inspection and says "this was actually fine"
or "this was a real defect you missed", that feedback directly
improves the agent's future performance.
"""

import sqlite3
from datetime import datetime, timedelta
from roboqa.utils.log import logger


class FeedbackLoop:
    """Manages human feedback and computes performance metrics for learning."""

    def __init__(self, db):
        self.db = db

    def record_feedback(self, inspection_id: str, is_correct: bool, notes: str = ""):
        """Record human feedback on an inspection result."""
        with sqlite3.connect(self.db.db_path) as conn:
            conn.execute(
                "INSERT INTO feedback (inspection_id, timestamp, is_correct, notes) VALUES (?, ?, ?, ?)",
                (inspection_id, datetime.now().isoformat(), int(is_correct), notes),
            )

    def get_recent_stats(self, hours: int = 24) -> dict:
        """
        Compute feedback statistics for threshold adjustment.

        Returns:
            total: number of feedback entries
            correct_rate: fraction of correct predictions
            false_positive_rate: fraction of flagged items that were actually fine
            false_negative_rate: estimated from "missed" feedback
        """
        with sqlite3.connect(self.db.db_path) as conn:
            cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()

            # Get all feedback in the window
            rows = conn.execute(
                """SELECT f.is_correct, i.is_defective
                   FROM feedback f
                   JOIN inspections i ON f.inspection_id = i.id
                   WHERE f.timestamp >= ?""",
                (cutoff,),
            ).fetchall()

            if not rows:
                return {"total": 0, "false_positive_rate": 0.0, "false_negative_rate": 0.0}

            total = len(rows)

            # False positives: agent said defective, human said it was fine
            false_positives = sum(
                1 for is_correct, is_defective in rows
                if not is_correct and is_defective
            )

            # False negatives: agent said OK, human said it was defective
            false_negatives = sum(
                1 for is_correct, is_defective in rows
                if not is_correct and not is_defective
            )

            flagged = sum(1 for _, is_defective in rows if is_defective)
            passed = total - flagged

            return {
                "total": total,
                "false_positive_rate": false_positives / max(flagged, 1),
                "false_negative_rate": false_negatives / max(passed, 1),
                "correct_rate": sum(1 for c, _ in rows if c) / total,
            }
