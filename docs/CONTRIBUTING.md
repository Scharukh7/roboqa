# Contributing to RoboQA

We welcome contributions. Here's how to get started.

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/roboqa.git
cd roboqa
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .  # Editable install
```

## Run Tests

```bash
pytest tests/ -v
```

## Project Structure

- `roboqa/agent/` — Core agent loop. Touch this carefully.
- `roboqa/perception/` — Camera and detection. Add new detector backends here.
- `roboqa/reasoning/` — Reasoning engine. Add new LLM providers or rules here.
- `roboqa/actions/` — Alert channels. Add new integrations (email, PagerDuty) here.
- `roboqa/memory/` — Database and feedback. The agent's persistent memory.
- `roboqa/dashboard/` — Streamlit UI.

## What We Need Help With

- **New detector backends** — YOLO, RT-DETR, or custom models
- **More alert integrations** — PagerDuty, email, SMS (Twilio), Microsoft Teams
- **MES connectors** — JobBOSS, Epicor, ProShop API integrations
- **Edge optimization** — TensorRT, OpenVINO, ONNX Runtime tuning
- **Dashboard improvements** — More charts, export features, multi-camera view
- **Documentation** — Tutorials, deployment guides, video walkthroughs

## Code Style

- Use type hints everywhere
- Docstrings on all public methods
- Keep dependencies minimal — every new dependency is a deployment burden
- If a feature needs a heavy dependency, make it optional with a graceful fallback
