"""
RoboQA Runner — Main entry point for running the agent.

Usage:
    python -m roboqa.run                          # Uses .env config
    python -m roboqa.run --source webcam           # Webcam
    python -m roboqa.run --source /path/to/images  # Image directory
    python -m roboqa.run --source demo             # Synthetic demo
"""

import argparse
import sys
from roboqa.utils.log import logger

from roboqa.config import AgentConfig
from roboqa.agent.core import RoboQAAgent


def main():
    parser = argparse.ArgumentParser(description="RoboQA — AI Quality Inspection Agent")
    parser.add_argument("--source", type=str, default=None,
                        help="Camera source: 0 (webcam), path to images, 'demo', or RTSP URL")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Anomaly detection threshold (0.0-1.0)")
    parser.add_argument("--part-type", type=str, default=None,
                        help="Part type being inspected")
    parser.add_argument("--batch-id", type=str, default=None,
                        help="Current batch ID")
    parser.add_argument("--show", action="store_true",
                        help="Show live video with annotations (requires display)")
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="Stop after N iterations (default: run forever)")
    args = parser.parse_args()

    # Load config from env, then override with CLI args
    config = AgentConfig.from_env()

    if args.source:
        if args.source == "webcam":
            config.camera.source = "0"
        else:
            config.camera.source = args.source
    if args.threshold:
        config.detector.confidence_threshold = args.threshold
    if args.part_type:
        config.part_type = args.part_type
    if args.batch_id:
        config.batch_id = args.batch_id

    # Configure logging
    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="<green>{time:HH:mm:ss}</green> | <level>{level:7s}</level> | {message}")
    logger.add("roboqa_data/agent.log", rotation="10 MB", level="DEBUG")

    # Create and run agent
    agent = RoboQAAgent(config)

    if args.show:
        _run_with_display(agent, args.max_iterations)
    else:
        agent.run(max_iterations=args.max_iterations)


def _run_with_display(agent: RoboQAAgent, max_iterations=None):
    """Run agent with OpenCV window showing live annotated frames."""
    import cv2
    from roboqa.utils.visualization import overlay_anomaly_heatmap, annotate_frame

    def on_inspection(result):
        if result.frame is not None:
            display = result.frame.copy()
            if result.anomaly_map is not None:
                display = overlay_anomaly_heatmap(display, result.anomaly_map, alpha=0.3)
            display = annotate_frame(
                display,
                anomaly_score=result.anomaly_score,
                is_defective=result.is_defective,
                severity=result.severity,
                decision=result.decision,
                threshold=agent._adaptive_threshold,
            )
            cv2.imshow("RoboQA Agent", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                agent.stop()
            elif key == ord("p"):
                agent.pause()

    agent.on_inspection(on_inspection)

    print("\nRoboQA Agent — Live View")
    print("  Press 'q' to quit, 'p' to pause\n")

    agent.run(max_iterations=max_iterations)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
