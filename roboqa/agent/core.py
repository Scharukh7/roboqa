"""
RoboQA Agent Core — The Perceive-Reason-Decide-Act-Learn Loop

This is what makes RoboQA an agent, not just a CV tool.
The agent runs autonomously, making decisions about defects
without human intervention, and learning from outcomes.
"""

import time
import uuid
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Callable
from pathlib import Path

import numpy as np
from roboqa.utils.log import logger

from roboqa.config import AgentConfig, Severity, AgentState
from roboqa.perception.detector import DefectDetector
from roboqa.perception.camera import CameraSource
from roboqa.reasoning.engine import ReasoningEngine
from roboqa.reasoning.patterns import PatternAnalyzer
from roboqa.actions.alerter import Alerter
from roboqa.actions.reporter import Reporter
from roboqa.memory.database import InspectionDB
from roboqa.memory.feedback import FeedbackLoop


@dataclass
class InspectionResult:
    """Result of a single inspection cycle."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: datetime = field(default_factory=datetime.now)
    # Perception
    anomaly_score: float = 0.0
    anomaly_map: Optional[np.ndarray] = None
    is_defective: bool = False
    # Reasoning
    severity: str = Severity.NONE
    reasoning: str = ""
    root_cause_hypothesis: str = ""
    # Decision
    decision: str = ""
    confidence: float = 0.0
    # Context
    batch_id: Optional[str] = None
    part_type: Optional[str] = None
    frame: Optional[np.ndarray] = None


class RoboQAAgent:
    """
    The autonomous inspection agent.

    This is NOT a simple detector. It's a full agent that:
    1. PERCEIVES - captures frames and detects anomalies
    2. REASONS - analyzes WHY a defect occurred using context + history
    3. DECIDES - autonomously chooses what action to take
    4. ACTS - executes the decision (alert, stop, adjust, log)
    5. LEARNS - incorporates feedback to improve over time

    The agent maintains state, adapts its behavior, and gets
    smarter with every inspection cycle.
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig.from_env()
        self.state = AgentState.IDLE
        self._running = False

        # Initialize all subsystems
        logger.info("Initializing RoboQA Agent...")

        # Perception
        self.camera = CameraSource(self.config.camera)
        self.detector = DefectDetector(self.config.detector)

        # Reasoning
        self.reasoning_engine = ReasoningEngine(self.config.reasoning)
        self.pattern_analyzer = PatternAnalyzer()

        # Actions
        self.alerter = Alerter(self.config.actions)
        self.reporter = Reporter()

        # Memory
        self.db = InspectionDB(self.config.memory.db_path)
        self.feedback = FeedbackLoop(self.db)

        # Agent state tracking
        self._inspection_count = 0
        self._defect_count = 0
        self._session_start = datetime.now()
        self._recent_results: list[InspectionResult] = []
        self._adaptive_threshold = self.config.detector.confidence_threshold

        # Callbacks for UI/dashboard integration
        self._on_inspection: Optional[Callable] = None
        self._on_defect: Optional[Callable] = None
        self._on_state_change: Optional[Callable] = None

        logger.info(
            f"Agent initialized | threshold={self._adaptive_threshold:.2f} | "
            f"camera={self.config.camera.source} | "
            f"reasoning={'LLM' if self.config.reasoning.anthropic_api_key else 'rule-based'}"
        )

    # ── Callbacks for dashboard integration ─────────────────────

    def on_inspection(self, callback: Callable):
        """Register callback for every inspection result."""
        self._on_inspection = callback

    def on_defect(self, callback: Callable):
        """Register callback for defect detections only."""
        self._on_defect = callback

    def on_state_change(self, callback: Callable):
        """Register callback for agent state transitions."""
        self._on_state_change = callback

    # ── The Agent Loop ──────────────────────────────────────────

    def run(self, max_iterations: Optional[int] = None):
        """
        Start the autonomous agent loop.

        This runs continuously until stopped, performing the full
        perceive-reason-decide-act-learn cycle on every frame.
        """
        self._running = True
        self._set_state(AgentState.INSPECTING)
        iteration = 0

        logger.info("Agent loop started. Press Ctrl+C to stop.")

        try:
            while self._running:
                if max_iterations and iteration >= max_iterations:
                    break

                result = self.step()

                if result and self._on_inspection:
                    self._on_inspection(result)

                iteration += 1
                time.sleep(self.config.inspection_interval)

        except KeyboardInterrupt:
            logger.info("Agent stopped by user.")
        finally:
            self.stop()

    def step(self) -> Optional[InspectionResult]:
        """
        Execute one full agent cycle: perceive → reason → decide → act → learn.

        Returns the inspection result, or None if no frame was captured.
        """
        result = InspectionResult(
            batch_id=self.config.batch_id,
            part_type=self.config.part_type,
        )

        # ── 1. PERCEIVE ─────────────────────────────────────────
        self._set_state(AgentState.INSPECTING)

        frame = self.camera.capture()
        if frame is None:
            return None

        result.frame = frame
        anomaly_score, anomaly_map = self.detector.detect(frame)
        result.anomaly_score = anomaly_score
        result.anomaly_map = anomaly_map
        result.is_defective = anomaly_score > self._adaptive_threshold

        # ── 2. REASON ───────────────────────────────────────────
        self._set_state(AgentState.REASONING)

        # Get recent context for reasoning
        recent_scores = [r.anomaly_score for r in self._recent_results[-50:]]
        recent_defects = [r for r in self._recent_results[-50:] if r.is_defective]

        # Pattern analysis (always runs, no LLM needed)
        pattern_context = self.pattern_analyzer.analyze(
            current_score=anomaly_score,
            recent_scores=recent_scores,
            defect_count_recent=len(recent_defects),
            total_inspections=self._inspection_count,
        )

        # Full reasoning (LLM if available, rule-based fallback)
        reasoning_output = self.reasoning_engine.reason(
            anomaly_score=anomaly_score,
            is_defective=result.is_defective,
            threshold=self._adaptive_threshold,
            pattern_context=pattern_context,
            part_type=self.config.part_type,
            recent_defect_rate=len(recent_defects) / max(len(recent_scores), 1),
        )

        result.severity = reasoning_output["severity"]
        result.reasoning = reasoning_output["reasoning"]
        result.root_cause_hypothesis = reasoning_output.get("root_cause", "")
        result.confidence = reasoning_output.get("confidence", 0.0)

        # ── 3. DECIDE ───────────────────────────────────────────
        decision = self._decide(result, pattern_context)
        result.decision = decision

        # ── 4. ACT ──────────────────────────────────────────────
        self._set_state(AgentState.ACTING)
        self._act(result, decision)

        # ── 5. LEARN ────────────────────────────────────────────
        self._set_state(AgentState.LEARNING)
        self._learn(result, pattern_context)

        # Update tracking
        self._inspection_count += 1
        if result.is_defective:
            self._defect_count += 1
        self._recent_results.append(result)
        if len(self._recent_results) > 200:
            self._recent_results = self._recent_results[-100:]

        # Store in database
        self.db.log_inspection(result)

        self._set_state(AgentState.INSPECTING)
        return result

    # ── Decision Making ─────────────────────────────────────────

    def _decide(self, result: InspectionResult, pattern_context: dict) -> str:
        """
        Autonomous decision-making based on severity + context.

        This is where the agent exercises judgment. Not every defect
        gets the same response — context matters.
        """
        if not result.is_defective:
            return "pass"

        severity = result.severity

        # Check if we're seeing a pattern (trend matters more than individual defects)
        is_trending = pattern_context.get("trend") == "increasing"
        is_spike = pattern_context.get("is_spike", False)

        # Decision matrix
        if severity == Severity.CRITICAL:
            return "stop_and_alert"

        elif severity == Severity.MAJOR:
            if is_trending or is_spike:
                return "stop_and_alert"
            return "alert_and_flag"

        elif severity == Severity.MINOR:
            if is_spike:
                return "alert_and_flag"
            return "flag_for_review"

        elif severity == Severity.COSMETIC:
            if is_trending:
                return "flag_for_review"
            return "log_only"

        return "log_only"

    # ── Action Execution ────────────────────────────────────────

    def _act(self, result: InspectionResult, decision: str):
        """Execute the decided action."""

        if decision == "pass":
            logger.debug(
                f"[PASS] score={result.anomaly_score:.3f} "
                f"(threshold={self._adaptive_threshold:.3f})"
            )
            return

        if decision == "stop_and_alert":
            logger.warning(
                f"[STOP] {result.severity.upper()} defect detected! "
                f"score={result.anomaly_score:.3f} | {result.reasoning}"
            )
            self.alerter.send_alert(
                severity=result.severity,
                message=f"CRITICAL: {result.reasoning}",
                inspection_id=result.id,
                anomaly_score=result.anomaly_score,
                root_cause=result.root_cause_hypothesis,
            )

        elif decision == "alert_and_flag":
            logger.warning(
                f"[ALERT] {result.severity} defect | "
                f"score={result.anomaly_score:.3f} | {result.reasoning}"
            )
            self.alerter.send_alert(
                severity=result.severity,
                message=result.reasoning,
                inspection_id=result.id,
                anomaly_score=result.anomaly_score,
            )

        elif decision == "flag_for_review":
            logger.info(
                f"[FLAG] {result.severity} defect flagged for review | "
                f"score={result.anomaly_score:.3f}"
            )

        elif decision == "log_only":
            logger.info(
                f"[LOG] {result.severity} defect logged | "
                f"score={result.anomaly_score:.3f}"
            )

        # Fire defect callback for dashboard
        if result.is_defective and self._on_defect:
            self._on_defect(result)

    # ── Learning ────────────────────────────────────────────────

    def _learn(self, result: InspectionResult, pattern_context: dict):
        """
        The agent's learning mechanism. This is what makes it get
        smarter over time, not just repeat the same behavior.
        """

        # 1. Adaptive threshold adjustment
        if self.config.detector.auto_adjust_threshold:
            self._adjust_threshold(pattern_context)

        # 2. Check for periodic report generation
        if self._inspection_count % self.config.memory.report_interval == 0:
            if self._inspection_count > 0:
                self.reporter.generate_shift_report(
                    db=self.db,
                    session_start=self._session_start,
                )

    def _adjust_threshold(self, pattern_context: dict):
        """
        Dynamically adjust the anomaly threshold based on recent performance.

        If we're getting too many false positives (operator keeps marking
        flagged items as OK), raise the threshold slightly.
        If we're missing defects (operator finds defects we missed),
        lower it.
        """
        feedback_stats = self.feedback.get_recent_stats()

        if feedback_stats["total"] < 10:
            return  # Not enough feedback to adjust

        false_positive_rate = feedback_stats.get("false_positive_rate", 0)
        false_negative_rate = feedback_stats.get("false_negative_rate", 0)

        old_threshold = self._adaptive_threshold

        if false_positive_rate > 0.3:
            # Too many false alarms — be less sensitive
            self._adaptive_threshold = min(
                0.95, self._adaptive_threshold + 0.02
            )
        elif false_negative_rate > 0.1:
            # Missing real defects — be more sensitive
            self._adaptive_threshold = max(
                0.1, self._adaptive_threshold - 0.03
            )

        if old_threshold != self._adaptive_threshold:
            logger.info(
                f"Threshold adjusted: {old_threshold:.3f} → "
                f"{self._adaptive_threshold:.3f} "
                f"(FP rate={false_positive_rate:.1%}, "
                f"FN rate={false_negative_rate:.1%})"
            )

    # ── Control Methods ─────────────────────────────────────────

    def stop(self):
        """Stop the agent loop gracefully."""
        self._running = False
        self._set_state(AgentState.IDLE)
        self.camera.release()
        logger.info(
            f"Agent stopped. Session: {self._inspection_count} inspections, "
            f"{self._defect_count} defects "
            f"({self._defect_count/max(self._inspection_count,1):.1%} rate)"
        )

    def pause(self):
        """Pause the agent (stops inspecting but keeps state)."""
        self._running = False
        self._set_state(AgentState.PAUSED)

    def submit_feedback(self, inspection_id: str, is_correct: bool, notes: str = ""):
        """
        Human feedback on an inspection result.
        This directly feeds the learning loop.
        """
        self.feedback.record_feedback(inspection_id, is_correct, notes)
        logger.info(
            f"Feedback recorded for {inspection_id}: "
            f"{'correct' if is_correct else 'incorrect'}"
        )

    def get_stats(self) -> dict:
        """Get current agent statistics."""
        uptime = (datetime.now() - self._session_start).total_seconds()
        return {
            "state": self.state,
            "uptime_seconds": uptime,
            "total_inspections": self._inspection_count,
            "total_defects": self._defect_count,
            "defect_rate": self._defect_count / max(self._inspection_count, 1),
            "current_threshold": self._adaptive_threshold,
            "inspections_per_minute": self._inspection_count / max(uptime / 60, 1),
            "session_start": self._session_start.isoformat(),
        }

    def _set_state(self, new_state: str):
        """Update agent state and notify listeners."""
        if self.state != new_state:
            self.state = new_state
            if self._on_state_change:
                self._on_state_change(new_state)
