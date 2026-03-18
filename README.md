# RoboQA — AI Agent for Manufacturing Quality Inspection

> An autonomous AI agent that perceives, reasons, decides, and acts on manufacturing defects in real-time. Not just a CV model with alerts — a full agent loop that gets smarter with every inspection.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![License: BSL 1.1](https://img.shields.io/badge/License-BSL_1.1-orange.svg)

## What is RoboQA?

RoboQA is an **AI agent** — not just a defect detection tool. Here's the difference:

| Dumb CV Tool | RoboQA Agent |
|---|---|
| Sees defect → sends alert | Sees defect → reasons about root cause → decides severity → takes action → learns from outcome |
| Fixed threshold | Adapts thresholds based on context (shift, lighting, part type) |
| Same accuracy forever | Gets better with every inspection via feedback loop |
| Needs human for every decision | Makes autonomous decisions, escalates only when uncertain |

### The Agent Loop

```
┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
│ PERCEIVE│────▶│ REASON  │────▶│ DECIDE  │────▶│  ACT    │────▶│  LEARN  │
│ CV model│     │ Why this│     │ Stop or │     │ Alert,  │     │ Update  │
│ + context│    │ defect? │     │ continue│     │ log,    │     │ model & │
│         │     │         │     │  ?      │     │ adjust  │     │ memory  │
└─────────┘     └─────────┘     └─────────┘     └─────────┘     └────┬────┘
     ▲                                                                │
     └────────────────────────────────────────────────────────────────┘
                              continuous loop
```

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/roboqa.git
cd roboqa
pip install -r requirements.txt
```

### 2. Run with demo images (no camera needed)

```bash
python -m roboqa.demo
```

### 3. Run with your webcam

```bash
python -m roboqa.run --source webcam
```

### 4. Launch the dashboard

```bash
streamlit run roboqa/dashboard/app.py
```

## How It Works

### Perception Layer
Uses **anomaly detection** (EfficientAD-style architecture) to detect defects without needing labeled defect images. Train on "good" parts only — the model learns what normal looks like and flags anything that deviates.

- Works with any USB camera, webcam, or IP camera
- Runs inference at 15+ FPS on CPU
- Adapts to lighting changes automatically

### Reasoning Layer
Connects perception output to a reasoning engine that analyzes patterns:

- "Defect rate spiked 3x in the last 20 minutes — correlates with batch #47"
- "This scratch pattern matches tool wear, not material defect"
- "False positive rate increased — likely lighting shift, adjusting threshold"

Uses an LLM (Claude API) when available, falls back to rule-based reasoning when offline.

### Decision Layer
Autonomous decision-making based on configurable policies:

- **Critical defect on safety part** → Stop line immediately
- **Cosmetic defect on non-critical part** → Log and continue
- **Gradual drift in defect rate** → Schedule maintenance alert
- **Uncertain classification** → Flag for human review

### Action Layer
Executes decisions without human intervention:

- Webhook alerts (Slack, Teams, SMS)
- Generates shift reports with defect analytics
- Adjusts inspection sensitivity in real-time
- Logs everything to SQLite for audit trail

### Learning Layer
Improves with every inspection:

- Human feedback ("this was actually fine" / "this was a real defect") retrains the model
- Tracks accuracy over time and self-reports performance degradation
- Builds a defect knowledge base per part type

## Project Structure

```
roboqa/
├── roboqa/
│   ├── __init__.py
│   ├── run.py              # Main entry point
│   ├── demo.py             # Demo mode with sample images
│   ├── config.py           # Configuration
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── core.py         # The agent loop (perceive-reason-decide-act-learn)
│   │   └── state.py        # Agent state machine
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── camera.py       # Camera capture (webcam, USB, IP)
│   │   ├── detector.py     # Anomaly detection model
│   │   └── preprocessor.py # Image preprocessing
│   ├── reasoning/
│   │   ├── __init__.py
│   │   ├── engine.py       # Reasoning engine (LLM + rule-based)
│   │   └── patterns.py     # Pattern analysis on defect history
│   ├── actions/
│   │   ├── __init__.py
│   │   ├── alerter.py      # Slack/webhook/SMS alerts
│   │   ├── reporter.py     # Report generation
│   │   └── controller.py   # Line control actions
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── database.py     # SQLite storage
│   │   └── feedback.py     # Human feedback loop
│   ├── dashboard/
│   │   └── app.py          # Streamlit dashboard
│   └── utils/
│       ├── __init__.py
│       └── visualization.py # Heatmap overlays, annotation
├── tests/
│   ├── test_agent.py
│   ├── test_detector.py
│   └── test_reasoning.py
├── docs/
│   ├── ARCHITECTURE.md
│   ├── PRODUCTION.md
│   └── CONTRIBUTING.md
├── demo_data/              # Sample images for demo mode
├── requirements.txt
├── setup.py
├── .gitignore
├── LICENSE
└── README.md
```

## Configuration

Create a `.env` file or set environment variables:

```bash
# Optional: enables LLM-powered reasoning (falls back to rules without it)
ANTHROPIC_API_KEY=your_key_here

# Optional: Slack alerts
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...

# Camera settings
CAMERA_SOURCE=0           # 0 for webcam, or RTSP URL
CAMERA_RESOLUTION=640x480

# Agent settings
CONFIDENCE_THRESHOLD=0.5  # Anomaly score threshold
AUTO_ADJUST_THRESHOLD=true
CRITICAL_DEFECT_ACTION=stop_and_alert
COSMETIC_DEFECT_ACTION=log_only
```

## For Manufacturing Shops

### Free Pilot Program
We offer a free 2-week pilot. We bring a laptop and camera, set up the system over your inspection station, and train the model on your specific parts. If it catches defects you'd have missed, we talk pricing. If not, we walk away.

**Contact:** [your email]
**Location:** Houston, TX — we come to you.

## Production Deployment

See [docs/PRODUCTION.md](docs/PRODUCTION.md) for:
- Deploying on Raspberry Pi 5 / Jetson Nano
- Multi-camera setups
- Integrating with MES/ERP systems
- Model retraining pipeline
- Monitoring and alerting in production

## License

**Business Source License 1.1** (BSL 1.1)

You can freely use, modify, and redistribute RoboQA for non-competitive purposes — internal tooling, research, education, or integration into products in different markets.

If you want to use RoboQA to build a **competing** manufacturing inspection product or service, you need a commercial license. Contact us.

After March 2030, the code converts to Apache 2.0 (fully open source).

**Why BSL?** We're building a business, not a charity. BSL lets us share the code publicly (so you can evaluate it, learn from it, and trust it), while protecting us from someone cloning the repo and undercutting us. Companies like MariaDB, CockroachDB, Sentry, and HashiCorp use the same model.

For commercial licensing inquiries: [your email]

## Contributing

See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md). PRs welcome.
