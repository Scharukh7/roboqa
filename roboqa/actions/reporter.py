"""
Reporter — Generates shift reports and analytics.
"""

from datetime import datetime
from typing import Optional
from roboqa.utils.log import logger


class Reporter:
    """Generates inspection reports and analytics summaries."""

    def generate_shift_report(self, db, session_start: datetime) -> dict:
        """Generate a shift report from the database."""
        stats = db.get_session_stats(session_start)

        report = {
            "generated_at": datetime.now().isoformat(),
            "session_start": session_start.isoformat(),
            "total_inspections": stats.get("total", 0),
            "defects_found": stats.get("defects", 0),
            "defect_rate": stats.get("defect_rate", 0.0),
            "severity_breakdown": stats.get("severity_breakdown", {}),
            "avg_anomaly_score": stats.get("avg_score", 0.0),
            "max_anomaly_score": stats.get("max_score", 0.0),
        }

        logger.info(
            f"Shift report: {report['total_inspections']} inspections, "
            f"{report['defects_found']} defects "
            f"({report['defect_rate']:.1%} rate)"
        )

        return report
