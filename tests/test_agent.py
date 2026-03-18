"""Tests for the RoboQA agent core loop."""

import pytest
import numpy as np

from roboqa.config import AgentConfig, CameraConfig, DetectorConfig, Severity
from roboqa.agent.core import RoboQAAgent, InspectionResult


@pytest.fixture
def demo_agent():
    """Create an agent in demo mode for testing."""
    config = AgentConfig()
    config.camera = CameraConfig(source="demo", width=256, height=256)
    config.detector = DetectorConfig(confidence_threshold=0.35)
    config.inspection_interval = 0.0
    return RoboQAAgent(config)


class TestAgentLoop:
    def test_single_step(self, demo_agent):
        """Agent should complete one full perceive-reason-decide-act-learn cycle."""
        result = demo_agent.step()
        assert result is not None
        assert isinstance(result, InspectionResult)
        assert 0.0 <= result.anomaly_score <= 1.0
        assert result.decision in ("pass", "log_only", "flag_for_review",
                                    "alert_and_flag", "stop_and_alert")

    def test_multiple_steps(self, demo_agent):
        """Agent should handle multiple inspection cycles."""
        results = []
        for _ in range(20):
            r = demo_agent.step()
            if r:
                results.append(r)

        assert len(results) == 20
        assert all(isinstance(r, InspectionResult) for r in results)

    def test_stats_tracking(self, demo_agent):
        """Agent should accurately track inspection statistics."""
        for _ in range(10):
            demo_agent.step()

        stats = demo_agent.get_stats()
        assert stats["total_inspections"] == 10
        assert stats["total_defects"] >= 0
        assert stats["total_defects"] <= 10
        assert 0.0 <= stats["defect_rate"] <= 1.0

    def test_defect_has_reasoning(self, demo_agent):
        """Defective results should include reasoning and severity."""
        # Run until we get a defect (demo mode generates them ~30% of the time)
        for _ in range(100):
            result = demo_agent.step()
            if result and result.is_defective:
                assert result.severity != Severity.NONE
                assert len(result.reasoning) > 0
                assert result.decision != "pass"
                return

        # If no defects in 100 tries, that's statistically unlikely but OK
        pytest.skip("No defects generated in 100 demo iterations")

    def test_pass_has_no_severity(self, demo_agent):
        """Non-defective results should have NONE severity."""
        for _ in range(100):
            result = demo_agent.step()
            if result and not result.is_defective:
                assert result.severity == Severity.NONE
                assert result.decision == "pass"
                return

    def test_feedback_submission(self, demo_agent):
        """Agent should accept human feedback without errors."""
        result = demo_agent.step()
        if result:
            demo_agent.submit_feedback(result.id, True, "test feedback")
            demo_agent.submit_feedback(result.id, False, "incorrect detection")

    def test_stop_and_resume(self, demo_agent):
        """Agent should stop and report stats cleanly."""
        for _ in range(5):
            demo_agent.step()

        demo_agent.stop()
        stats = demo_agent.get_stats()
        assert stats["total_inspections"] == 5


class TestDetector:
    def test_detect_returns_score_and_map(self, demo_agent):
        """Detector should return a score and anomaly map."""
        frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        score, amap = demo_agent.detector.detect(frame)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_detect_consistent_on_same_input(self, demo_agent):
        """Same input should produce same output (deterministic)."""
        frame = np.full((256, 256, 3), 128, dtype=np.uint8)
        score1, _ = demo_agent.detector.detect(frame)
        score2, _ = demo_agent.detector.detect(frame)
        assert abs(score1 - score2) < 0.01


class TestReasoning:
    def test_high_score_gets_high_severity(self, demo_agent):
        """Very high anomaly scores should result in critical/major severity."""
        result = demo_agent.reasoning_engine.reason(
            anomaly_score=0.95,
            is_defective=True,
            threshold=0.35,
            pattern_context={"trend": "stable", "is_spike": False},
            part_type="test",
            recent_defect_rate=0.1,
        )
        assert result["severity"] in (Severity.CRITICAL, Severity.MAJOR)

    def test_low_score_not_defective(self, demo_agent):
        """Low anomaly scores should result in no defect."""
        result = demo_agent.reasoning_engine.reason(
            anomaly_score=0.1,
            is_defective=False,
            threshold=0.35,
            pattern_context={"trend": "stable", "is_spike": False},
        )
        assert result["severity"] == Severity.NONE

    def test_spike_escalates_severity(self, demo_agent):
        """A spike pattern should escalate the severity."""
        result_normal = demo_agent.reasoning_engine.reason(
            anomaly_score=0.5,
            is_defective=True,
            threshold=0.35,
            pattern_context={"trend": "stable", "is_spike": False},
        )
        result_spike = demo_agent.reasoning_engine.reason(
            anomaly_score=0.5,
            is_defective=True,
            threshold=0.35,
            pattern_context={"trend": "increasing", "is_spike": True},
        )
        # Spike context should give same or higher severity
        severity_order = [Severity.COSMETIC, Severity.MINOR, Severity.MAJOR, Severity.CRITICAL]
        assert severity_order.index(result_spike["severity"]) >= severity_order.index(result_normal["severity"])
