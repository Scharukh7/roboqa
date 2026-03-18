"""
RoboQA Configuration

All settings with sensible defaults. Override via .env file or environment variables.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CameraConfig:
    source: str = "0"  # "0" for webcam, RTSP URL, or path to image directory
    width: int = 640
    height: int = 480
    fps: int = 15


@dataclass
class DetectorConfig:
    model_name: str = "efficientad"  # or "padim", "patchcore"
    input_size: tuple = (256, 256)
    confidence_threshold: float = 0.5
    auto_adjust_threshold: bool = True
    # Path to trained model weights (None = use pretrained / train fresh)
    model_path: Optional[str] = None
    # Path to directory of "good" reference images for training
    reference_images_path: Optional[str] = None


@dataclass
class ReasoningConfig:
    # LLM-powered reasoning (optional)
    anthropic_api_key: Optional[str] = None
    llm_model: str = "claude-sonnet-4-20250514"
    # Fall back to rule-based reasoning if no API key
    use_rules_fallback: bool = True
    # How many recent inspections to include in reasoning context
    context_window: int = 50


@dataclass
class ActionConfig:
    # Slack webhook for alerts
    slack_webhook_url: Optional[str] = None
    # What to do on different defect severities
    critical_action: str = "stop_and_alert"  # stop_and_alert, alert_only, log_only
    major_action: str = "alert_only"
    minor_action: str = "log_only"
    cosmetic_action: str = "log_only"
    # Cooldown between alerts (seconds) to prevent spam
    alert_cooldown: int = 60


@dataclass
class MemoryConfig:
    db_path: str = "roboqa_data/roboqa.db"
    # How many inspections to keep in memory
    max_history: int = 10000
    # Auto-export reports every N inspections
    report_interval: int = 500


@dataclass
class AgentConfig:
    """Master configuration for the RoboQA agent."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)
    actions: ActionConfig = field(default_factory=ActionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    # Agent behavior
    inspection_interval: float = 0.5  # seconds between inspections
    batch_id: Optional[str] = None
    part_type: Optional[str] = None
    line_id: str = "line_1"

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Load configuration from environment variables / .env file."""
        from dotenv import load_dotenv
        load_dotenv()

        config = cls()

        # Camera
        if src := os.getenv("CAMERA_SOURCE"):
            config.camera.source = src
        if res := os.getenv("CAMERA_RESOLUTION"):
            w, h = res.split("x")
            config.camera.width, config.camera.height = int(w), int(h)

        # Detector
        if thresh := os.getenv("CONFIDENCE_THRESHOLD"):
            config.detector.confidence_threshold = float(thresh)
        if adj := os.getenv("AUTO_ADJUST_THRESHOLD"):
            config.detector.auto_adjust_threshold = adj.lower() == "true"
        if mp := os.getenv("MODEL_PATH"):
            config.detector.model_path = mp
        if rp := os.getenv("REFERENCE_IMAGES_PATH"):
            config.detector.reference_images_path = rp

        # Reasoning
        config.reasoning.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

        # Actions
        config.reasoning.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        config.actions.slack_webhook_url = os.getenv("SLACK_WEBHOOK_URL")
        if ca := os.getenv("CRITICAL_DEFECT_ACTION"):
            config.actions.critical_action = ca

        # Memory
        if db := os.getenv("DB_PATH"):
            config.memory.db_path = db

        # Agent
        if pt := os.getenv("PART_TYPE"):
            config.part_type = pt
        if lid := os.getenv("LINE_ID"):
            config.line_id = lid

        return config


# Defect severity levels
class Severity:
    CRITICAL = "critical"   # Safety risk, stop production
    MAJOR = "major"         # Functional impact, alert immediately
    MINOR = "minor"         # Quality concern, log and review
    COSMETIC = "cosmetic"   # Visual only, log
    NONE = "none"           # No defect detected


# Agent states
class AgentState:
    IDLE = "idle"
    INSPECTING = "inspecting"
    REASONING = "reasoning"
    ACTING = "acting"
    LEARNING = "learning"
    ERROR = "error"
    PAUSED = "paused"
