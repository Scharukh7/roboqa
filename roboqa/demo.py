"""
RoboQA Demo — Run the full agent loop with synthetic data.

No camera, no API keys, no setup. Just run:
    python -m roboqa.demo

This demonstrates the complete perceive-reason-decide-act-learn cycle.
"""

import sys
from roboqa.utils.log import logger

from roboqa.config import AgentConfig, CameraConfig, DetectorConfig, ReasoningConfig
from roboqa.agent.core import RoboQAAgent


def run_demo(num_iterations: int = 50):
    """Run a demo of the RoboQA agent with synthetic images."""

    config = AgentConfig(
        camera=CameraConfig(source="demo", width=320, height=240),
        detector=DetectorConfig(
            confidence_threshold=0.35,
            auto_adjust_threshold=True,
        ),
        reasoning=ReasoningConfig(use_rules_fallback=True),
    )
    config.part_type = "demo_metal_part"
    config.batch_id = "DEMO-001"
    config.inspection_interval = 0.3

    agent = RoboQAAgent(config)
    defect_log = []

    def on_inspection(result):
        status = "DEFECT" if result.is_defective else "  OK  "
        bar = "█" * int(result.anomaly_score * 20) + "░" * (20 - int(result.anomaly_score * 20))
        print(
            f"  [{status}] {bar} {result.anomaly_score:.3f} "
            f"| {result.severity:10s} | {result.decision}",
            flush=True,
        )
        if result.is_defective:
            defect_log.append(result)

    agent.on_inspection(on_inspection)

    print("\n" + "=" * 72)
    print("  RoboQA Agent — Demo Mode")
    print("  Perceive → Reason → Decide → Act → Learn")
    print("=" * 72)
    print(f"  Part type:  {config.part_type}")
    print(f"  Batch:      {config.batch_id}")
    print(f"  Threshold:  {config.detector.confidence_threshold}")
    print(f"  Reasoning:  rule-based (no API key)")
    print(f"  Iterations: {num_iterations}")
    print("=" * 72 + "\n")
    print("  Status   Score                    Value   Severity     Decision")
    print("  " + "-" * 68)

    agent.run(max_iterations=num_iterations)

    stats = agent.get_stats()
    print("\n" + "=" * 72)
    print("  Session Summary")
    print("=" * 72)
    print(f"  Total inspections:    {stats['total_inspections']}")
    print(f"  Defects found:        {stats['total_defects']}")
    print(f"  Defect rate:          {stats['defect_rate']:.1%}")
    print(f"  Current threshold:    {stats['current_threshold']:.3f}")
    print(f"  Inspections/min:      {stats['inspections_per_minute']:.1f}")

    if defect_log:
        print(f"\n  Defect breakdown:")
        severity_counts = {}
        for d in defect_log:
            severity_counts[d.severity] = severity_counts.get(d.severity, 0) + 1
        for sev, count in sorted(severity_counts.items()):
            print(f"    {sev:12s}: {count}")
        last = defect_log[-1]
        print(f"\n  Last defect reasoning:")
        print(f"    \"{last.reasoning}\"")
        if last.root_cause_hypothesis:
            print(f"    Root cause: \"{last.root_cause_hypothesis}\"")

    print("\n" + "=" * 72)
    print("  Next steps:")
    print("    python -m roboqa.run --source webcam")
    print("    streamlit run roboqa/dashboard/app.py")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    run_demo(iterations)
