"""
Alerter — Sends notifications when the agent decides to act.

Supports: Slack webhooks, console logging, file logging.
Easily extensible for SMS (Twilio), email, PagerDuty, etc.
"""

import json
import time
from typing import Optional
from roboqa.utils.log import logger

from roboqa.config import ActionConfig


class Alerter:
    """Sends alerts via configured channels with cooldown to prevent spam."""

    def __init__(self, config: ActionConfig):
        self.config = config
        self._last_alert_time: float = 0
        self._alert_count = 0

    def send_alert(
        self,
        severity: str,
        message: str,
        inspection_id: str = "",
        anomaly_score: float = 0.0,
        root_cause: str = "",
    ):
        """Send an alert through all configured channels."""

        # Cooldown check — don't spam
        now = time.time()
        if now - self._last_alert_time < self.config.alert_cooldown:
            logger.debug(f"Alert suppressed (cooldown): {message}")
            return

        self._last_alert_time = now
        self._alert_count += 1

        alert_data = {
            "severity": severity,
            "message": message,
            "inspection_id": inspection_id,
            "anomaly_score": round(anomaly_score, 4),
            "root_cause": root_cause,
            "alert_number": self._alert_count,
        }

        # Slack webhook
        if self.config.slack_webhook_url:
            self._send_slack(alert_data)

        # Always log to console
        self._log_alert(alert_data)

    def _send_slack(self, alert_data: dict):
        """Send alert to Slack via webhook."""
        try:
            import httpx

            severity_emoji = {
                "critical": "🔴",
                "major": "🟠",
                "minor": "🟡",
                "cosmetic": "⚪",
            }

            emoji = severity_emoji.get(alert_data["severity"], "⚪")
            blocks = [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": f"{emoji} RoboQA: {alert_data['severity'].upper()} Defect Detected",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Score:* {alert_data['anomaly_score']:.3f}"},
                        {"type": "mrkdwn", "text": f"*ID:* {alert_data['inspection_id']}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Analysis:* {alert_data['message']}",
                    },
                },
            ]

            if alert_data.get("root_cause"):
                blocks.append({
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Possible Root Cause:* {alert_data['root_cause']}",
                    },
                })

            payload = {"blocks": blocks}

            response = httpx.post(
                self.config.slack_webhook_url,
                json=payload,
                timeout=5.0,
            )
            if response.status_code == 200:
                logger.debug("Slack alert sent successfully")
            else:
                logger.warning(f"Slack alert failed: {response.status_code}")

        except Exception as e:
            logger.warning(f"Failed to send Slack alert: {e}")

    def _log_alert(self, alert_data: dict):
        """Log alert to console with severity-appropriate level."""
        severity = alert_data["severity"]
        msg = (
            f"[ALERT #{alert_data['alert_number']}] "
            f"{severity.upper()} | score={alert_data['anomaly_score']:.3f} | "
            f"{alert_data['message']}"
        )

        if severity == "critical":
            logger.critical(msg)
        elif severity == "major":
            logger.warning(msg)
        else:
            logger.info(msg)
