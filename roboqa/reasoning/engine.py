"""
Reasoning Engine — The brain of the agent.

This is what separates RoboQA from a dumb CV tool.
It doesn't just detect — it REASONS about what it sees.

Two modes:
1. LLM-powered (Claude API) — rich contextual reasoning
2. Rule-based fallback — works offline, no API needed
"""

from typing import Optional
from roboqa.utils.log import logger

from roboqa.config import ReasoningConfig, Severity


class ReasoningEngine:
    """
    Reasons about defect observations using context and history.

    Given a detection result + context, the engine determines:
    - What severity level this defect represents
    - What might have caused it (root cause hypothesis)
    - What the confidence level is
    - What the broader pattern suggests
    """

    def __init__(self, config: ReasoningConfig):
        self.config = config
        self._llm_client = None

        if config.anthropic_api_key:
            try:
                import anthropic
                self._llm_client = anthropic.Anthropic(api_key=config.anthropic_api_key)
                logger.info("Reasoning engine: LLM mode (Claude API)")
            except ImportError:
                logger.warning("anthropic package not installed — using rule-based reasoning")
        else:
            logger.info("Reasoning engine: rule-based mode (no API key)")

    def reason(
        self,
        anomaly_score: float,
        is_defective: bool,
        threshold: float,
        pattern_context: dict,
        part_type: Optional[str] = None,
        recent_defect_rate: float = 0.0,
    ) -> dict:
        """
        Reason about an inspection observation.

        Returns a dict with:
            severity: str - defect severity level
            reasoning: str - human-readable reasoning
            root_cause: str - hypothesis about root cause
            confidence: float - confidence in the assessment
        """
        if not is_defective:
            return {
                "severity": Severity.NONE,
                "reasoning": "Part within normal parameters.",
                "root_cause": "",
                "confidence": 1.0 - anomaly_score,
            }

        if self._llm_client:
            return self._reason_llm(
                anomaly_score, threshold, pattern_context,
                part_type, recent_defect_rate,
            )

        return self._reason_rules(
            anomaly_score, threshold, pattern_context,
            part_type, recent_defect_rate,
        )

    # ── LLM-Powered Reasoning ──────────────────────────────────

    def _reason_llm(
        self,
        anomaly_score: float,
        threshold: float,
        pattern_context: dict,
        part_type: Optional[str],
        recent_defect_rate: float,
    ) -> dict:
        """Use Claude to reason about the defect in context."""
        try:
            prompt = self._build_reasoning_prompt(
                anomaly_score, threshold, pattern_context,
                part_type, recent_defect_rate,
            )

            response = self._llm_client.messages.create(
                model=self.config.llm_model,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
                system=(
                    "You are a manufacturing quality control AI agent. "
                    "Analyze the defect data and respond with a JSON object containing: "
                    "severity (critical/major/minor/cosmetic), "
                    "reasoning (1-2 sentences), "
                    "root_cause (brief hypothesis), "
                    "confidence (0.0 to 1.0). "
                    "Be concise and actionable. Respond ONLY with the JSON."
                ),
            )

            import json
            text = response.content[0].text.strip()
            # Handle potential markdown wrapping
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0]
            result = json.loads(text)

            return {
                "severity": result.get("severity", Severity.MINOR),
                "reasoning": result.get("reasoning", "LLM analysis complete."),
                "root_cause": result.get("root_cause", ""),
                "confidence": float(result.get("confidence", 0.5)),
            }

        except Exception as e:
            logger.warning(f"LLM reasoning failed ({e}), falling back to rules")
            return self._reason_rules(
                anomaly_score, threshold, pattern_context,
                part_type, recent_defect_rate,
            )

    def _build_reasoning_prompt(
        self,
        anomaly_score: float,
        threshold: float,
        pattern_context: dict,
        part_type: Optional[str],
        recent_defect_rate: float,
    ) -> str:
        """Build a structured prompt for the LLM."""
        lines = [
            f"Anomaly score: {anomaly_score:.3f} (threshold: {threshold:.3f})",
            f"Score deviation above threshold: {anomaly_score - threshold:.3f}",
            f"Part type: {part_type or 'unknown'}",
            f"Recent defect rate: {recent_defect_rate:.1%}",
        ]

        if pattern_context:
            lines.append(f"Trend: {pattern_context.get('trend', 'stable')}")
            lines.append(f"Spike detected: {pattern_context.get('is_spike', False)}")
            if pattern_context.get("avg_score"):
                lines.append(f"Average recent score: {pattern_context['avg_score']:.3f}")

        return "\n".join(lines)

    # ── Rule-Based Reasoning (Offline Fallback) ────────────────

    def _reason_rules(
        self,
        anomaly_score: float,
        threshold: float,
        pattern_context: dict,
        part_type: Optional[str],
        recent_defect_rate: float,
    ) -> dict:
        """
        Deterministic rule-based reasoning.
        Works offline with zero dependencies.
        """
        # Severity based on how far above threshold
        margin = anomaly_score - threshold

        if margin > 0.4:
            severity = Severity.CRITICAL
        elif margin > 0.25:
            severity = Severity.MAJOR
        elif margin > 0.1:
            severity = Severity.MINOR
        else:
            severity = Severity.COSMETIC

        # Build reasoning text
        reasoning_parts = []

        if severity == Severity.CRITICAL:
            reasoning_parts.append(
                f"High anomaly score ({anomaly_score:.2f}) significantly exceeds "
                f"threshold ({threshold:.2f})."
            )
        elif severity == Severity.MAJOR:
            reasoning_parts.append(
                f"Anomaly score ({anomaly_score:.2f}) substantially above "
                f"threshold ({threshold:.2f})."
            )
        else:
            reasoning_parts.append(
                f"Anomaly score ({anomaly_score:.2f}) above "
                f"threshold ({threshold:.2f})."
            )

        # Add trend context
        trend = pattern_context.get("trend", "stable")
        if trend == "increasing":
            reasoning_parts.append("Defect rate is trending upward.")
            # Upgrade severity if trend is bad
            if severity == Severity.COSMETIC:
                severity = Severity.MINOR
            elif severity == Severity.MINOR:
                severity = Severity.MAJOR
        elif trend == "spike":
            reasoning_parts.append("Sudden spike in defect rate detected.")

        # Root cause hypothesis based on patterns
        root_cause = self._hypothesize_root_cause(
            anomaly_score, pattern_context, recent_defect_rate,
        )

        # Confidence based on consistency of signals
        confidence = min(0.95, 0.5 + margin)
        if pattern_context.get("is_spike"):
            confidence = max(confidence, 0.7)

        return {
            "severity": severity,
            "reasoning": " ".join(reasoning_parts),
            "root_cause": root_cause,
            "confidence": confidence,
        }

    def _hypothesize_root_cause(
        self,
        anomaly_score: float,
        pattern_context: dict,
        recent_defect_rate: float,
    ) -> str:
        """Generate a root cause hypothesis from patterns."""
        trend = pattern_context.get("trend", "stable")
        is_spike = pattern_context.get("is_spike", False)

        if is_spike and recent_defect_rate > 0.3:
            return (
                "Sudden defect spike suggests a process change — "
                "check for tool changeover, new material batch, or "
                "machine calibration shift."
            )
        elif trend == "increasing":
            return (
                "Gradually increasing defect rate suggests progressive "
                "tool wear or degrading machine calibration."
            )
        elif anomaly_score > 0.8:
            return (
                "Very high anomaly score suggests a significant deviation — "
                "possible material defect or machine malfunction."
            )
        elif recent_defect_rate > 0.15:
            return (
                "Elevated defect rate across recent inspections — "
                "consider environmental factors (lighting, temperature) or "
                "systematic process issue."
            )
        return "Isolated defect — may be material-specific or random occurrence."
