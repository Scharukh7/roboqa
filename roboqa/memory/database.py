"""
Inspection Database — The agent's persistent memory.

Every inspection result is stored, creating the data flywheel
that makes the agent smarter over time.
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Optional
from roboqa.utils.log import logger


class InspectionDB:
    """SQLite-backed storage for inspection results and agent memory."""

    def __init__(self, db_path: str = "roboqa_data/roboqa.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    anomaly_score REAL NOT NULL,
                    is_defective INTEGER NOT NULL,
                    severity TEXT,
                    reasoning TEXT,
                    root_cause TEXT,
                    decision TEXT,
                    confidence REAL,
                    batch_id TEXT,
                    part_type TEXT,
                    threshold_used REAL
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    inspection_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    is_correct INTEGER NOT NULL,
                    notes TEXT,
                    FOREIGN KEY (inspection_id) REFERENCES inspections(id)
                );

                CREATE TABLE IF NOT EXISTS agent_state (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    updated_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_inspections_timestamp
                    ON inspections(timestamp);
                CREATE INDEX IF NOT EXISTS idx_inspections_defective
                    ON inspections(is_defective);
                CREATE INDEX IF NOT EXISTS idx_inspections_severity
                    ON inspections(severity);
            """)

    def log_inspection(self, result) -> None:
        """Store an inspection result."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO inspections
                   (id, timestamp, anomaly_score, is_defective, severity,
                    reasoning, root_cause, decision, confidence,
                    batch_id, part_type)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    result.id,
                    result.timestamp.isoformat(),
                    result.anomaly_score,
                    int(result.is_defective),
                    result.severity,
                    result.reasoning,
                    result.root_cause_hypothesis,
                    result.decision,
                    result.confidence,
                    result.batch_id,
                    result.part_type,
                ),
            )

    def get_recent_inspections(self, limit: int = 100) -> list[dict]:
        """Get the most recent inspections."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM inspections ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_session_stats(self, session_start: datetime) -> dict:
        """Get statistics for the current session."""
        with sqlite3.connect(self.db_path) as conn:
            start_str = session_start.isoformat()

            total = conn.execute(
                "SELECT COUNT(*) FROM inspections WHERE timestamp >= ?",
                (start_str,),
            ).fetchone()[0]

            defects = conn.execute(
                "SELECT COUNT(*) FROM inspections WHERE timestamp >= ? AND is_defective = 1",
                (start_str,),
            ).fetchone()[0]

            avg_score = conn.execute(
                "SELECT AVG(anomaly_score) FROM inspections WHERE timestamp >= ?",
                (start_str,),
            ).fetchone()[0] or 0.0

            max_score = conn.execute(
                "SELECT MAX(anomaly_score) FROM inspections WHERE timestamp >= ?",
                (start_str,),
            ).fetchone()[0] or 0.0

            # Severity breakdown
            severity_rows = conn.execute(
                """SELECT severity, COUNT(*) as cnt FROM inspections
                   WHERE timestamp >= ? AND is_defective = 1
                   GROUP BY severity""",
                (start_str,),
            ).fetchall()
            severity_breakdown = {row[0]: row[1] for row in severity_rows}

            return {
                "total": total,
                "defects": defects,
                "defect_rate": defects / max(total, 1),
                "avg_score": avg_score,
                "max_score": max_score,
                "severity_breakdown": severity_breakdown,
            }

    def get_defect_trend(self, window_minutes: int = 60, bucket_minutes: int = 5) -> list[dict]:
        """Get defect rate trend over time, bucketed by interval."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """SELECT
                    strftime('%Y-%m-%d %H:%M', timestamp, 'unixepoch',
                        printf('-%d minutes', cast(strftime('%M', timestamp) as integer) % ?)) as bucket,
                    COUNT(*) as total,
                    SUM(is_defective) as defects,
                    AVG(anomaly_score) as avg_score
                   FROM inspections
                   WHERE timestamp >= datetime('now', printf('-%d minutes', ?))
                   GROUP BY bucket
                   ORDER BY bucket""",
                (bucket_minutes, window_minutes),
            ).fetchall()

            return [
                {
                    "time": row[0],
                    "total": row[1],
                    "defects": row[2],
                    "defect_rate": row[2] / max(row[1], 1),
                    "avg_score": row[3],
                }
                for row in rows
            ]
