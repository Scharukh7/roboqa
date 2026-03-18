# RoboQA Architecture

## Agent Loop

RoboQA follows the classic AI agent architecture: **Perceive → Reason → Decide → Act → Learn**.

This is NOT a pipeline — it's a loop. The Learn step feeds back into Perceive, making the agent improve with every cycle.

## Module Responsibilities

### Perception (`roboqa/perception/`)

**Camera** — Abstracts the image source. Supports webcam, USB cameras, RTSP streams, image directories, and a synthetic demo mode. Produces frames at a configurable rate.

**Detector** — Anomaly detection model. Three backends:
- **Feature-based** (default): Pretrained ResNet-18 feature extractor + Mahalanobis distance. Trained on "good" images only (unsupervised). ~10 FPS on CPU.
- **Anomalib**: Production-grade EfficientAD, PatchCore, or PaDiM. State-of-the-art accuracy. Requires separate training step.
- **Statistical fallback**: Histogram comparison. No PyTorch needed. Basic but functional.

Output: anomaly score (0-1) and spatial anomaly heatmap.

### Reasoning (`roboqa/reasoning/`)

**Engine** — Determines *why* a defect occurred and how severe it is. Two modes:
- **LLM-powered**: Sends anomaly data + context to Claude API. Gets rich, contextual analysis including root cause hypotheses.
- **Rule-based fallback**: Deterministic severity classification based on score margin, trend, and patterns. Works offline with zero latency.

**Pattern Analyzer** — Statistical analysis of recent inspection history. Detects trends (increasing/decreasing/stable), spikes (z-score > 3), and drift. Runs on every cycle, feeds context to both LLM and rule-based reasoning.

### Decision (`roboqa/agent/core.py::_decide`)

Autonomous decision-making. Maps (severity + context) → action:
- Critical + any context → stop_and_alert
- Major + trending/spike → stop_and_alert
- Major + stable → alert_and_flag
- Minor + spike → alert_and_flag
- Minor + stable → flag_for_review
- Cosmetic + trending → flag_for_review
- Cosmetic + stable → log_only

This is where the agent exercises *judgment*. The same defect severity gets different responses depending on whether it's an isolated event or part of a pattern.

### Actions (`roboqa/actions/`)

**Alerter** — Sends Slack webhooks with structured data (severity, score, root cause). Has a cooldown to prevent alert fatigue.

**Reporter** — Generates shift reports with defect counts, severity breakdown, trend analysis.

**Controller** — Interface for production line control (stop, pause, resume). Currently a placeholder; in production, connects to PLC via Modbus/OPC-UA.

### Memory (`roboqa/memory/`)

**Database** — SQLite storage for all inspections. Enables historical analysis, trend detection, and audit trails. Every inspection is logged with full context.

**Feedback Loop** — Records human corrections ("this flagged part was actually fine" / "you missed this defect"). Computes false positive/negative rates that directly feed the threshold adjustment in the learning step.

### Learning (`roboqa/agent/core.py::_learn`)

**Adaptive threshold** — If humans keep marking flagged items as OK (high false positive rate), the agent raises its threshold. If humans find defects the agent missed (false negatives), it lowers the threshold. This is a simple but effective form of online learning.

**Future**: Periodic model retraining on accumulated customer data, active learning (agent asks for labels on uncertain cases), and transfer learning across customers.

## Data Flow

```
Frame (640x480 BGR)
    │
    ▼
┌─────────────────────────┐
│  Detector.detect(frame)  │
│  → anomaly_score: float  │
│  → anomaly_map: ndarray  │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  PatternAnalyzer.analyze │ ←── recent_scores (last 50)
│  → trend, is_spike,     │
│    zscore, avg, std      │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  ReasoningEngine.reason  │ ←── pattern_context + part_type
│  → severity, reasoning,  │     + recent_defect_rate
│    root_cause, confidence│
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Agent._decide()         │ ←── severity + pattern_context
│  → decision (action str) │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Agent._act()            │ → Alerter, Logger, Controller
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Agent._learn()          │ ←── FeedbackLoop stats
│  → adjust threshold      │
│  → generate reports      │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  InspectionDB.log()      │ → SQLite (persistent memory)
└─────────────────────────┘
```

## Why This Architecture?

**Modular** — Each layer can be swapped independently. Want to use YOLO instead of anomaly detection? Replace the Detector. Want to use GPT-4 instead of Claude? Change the ReasoningEngine. Want to add email alerts? Add a method to Alerter.

**Offline-first** — Every component has an offline fallback. No API key? Rule-based reasoning. No PyTorch? Statistical detector. No Slack? Console logging. The agent always works.

**Auditable** — Every decision is logged with full context: what the agent saw, what it reasoned, what it decided, and why. This matters for manufacturing quality compliance (ISO 9001, AS9100).
