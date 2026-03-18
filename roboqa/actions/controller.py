"""
Controller — Line control actions (stop, pause, resume).
Placeholder for MES/PLC integration.
"""

from roboqa.utils.log import logger


class LineController:
    """Interface for controlling the production line."""

    def stop_line(self, reason: str):
        """Stop the production line (placeholder for PLC/MES integration)."""
        logger.critical(f"LINE STOP REQUESTED: {reason}")
        # In production: send command to PLC via Modbus/OPC-UA
        # For now, just log it

    def pause_line(self, reason: str):
        logger.warning(f"LINE PAUSE REQUESTED: {reason}")

    def resume_line(self):
        logger.info("LINE RESUME REQUESTED")
