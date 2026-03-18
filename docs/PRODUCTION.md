# Production Deployment Guide

How to take RoboQA from a laptop demo to a real manufacturing floor.

## Architecture: Demo vs Production

```
DEMO (laptop)                    PRODUCTION (edge device)
─────────────                    ──────────────────────────
Webcam/synthetic                 Industrial USB camera ($50-80)
  ↓                                ↓
Laptop GPU/CPU                   Raspberry Pi 5 / Jetson Orin Nano
  ↓                                ↓
SQLite local                     SQLite local + cloud sync
  ↓                                ↓
Streamlit dashboard              Web dashboard (hosted) + Slack alerts
```

## Phase 1: Single-Camera Deployment ($200)

### Hardware

| Component | Recommended | Cost |
|-----------|-------------|------|
| Edge compute | Raspberry Pi 5 (8GB) | $80 |
| Camera | Arducam USB 1080p (industrial) | $50 |
| Mount | Articulating arm + clamp | $25 |
| SD card | 64GB A2 speed | $15 |
| Case + power | Official Pi 5 case + 27W PSU | $25 |
| **Total** | | **~$195** |

### Setup on Raspberry Pi 5

```bash
# Flash Raspberry Pi OS (64-bit) using Raspberry Pi Imager
# SSH into the Pi, then:

sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-pip python3-venv libopencv-dev

# Create virtual environment
python3 -m venv ~/roboqa-env
source ~/roboqa-env/bin/activate

# Install RoboQA
git clone https://github.com/YOUR_USERNAME/roboqa.git
cd roboqa
pip install -r requirements.txt
pip install onnxruntime  # For optimized inference on Pi

# Test camera
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK' if cap.isOpened() else 'FAIL')"

# Run the agent
python -m roboqa.run --source 0 --part-type "cnc_bracket" --headless
```

### Model Optimization for Pi

The built-in detector runs at ~5-10 FPS on Pi 5. To get faster:

```bash
# Export model to ONNX (do this on your laptop)
python -c "
from roboqa.perception.detector import DefectDetector
from roboqa.config import DetectorConfig
import torch

config = DetectorConfig()
det = DefectDetector(config)
det._init_feature_extractor()

# Export to ONNX
dummy = torch.randn(1, 3, 256, 256)
torch.onnx.export(det._feature_extractor, dummy, 'model.onnx', opset_version=13)
print('Exported to model.onnx')
"

# Copy model.onnx to Pi, then set MODEL_PATH=model.onnx in .env
```

### Auto-start on Boot

```bash
# Create systemd service
sudo tee /etc/systemd/system/roboqa.service << 'EOF'
[Unit]
Description=RoboQA Inspection Agent
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/roboqa
Environment="PATH=/home/pi/roboqa-env/bin"
ExecStart=/home/pi/roboqa-env/bin/python -m roboqa.run --source 0 --headless
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl enable roboqa
sudo systemctl start roboqa

# Check status
sudo systemctl status roboqa
journalctl -u roboqa -f  # Live logs
```

## Phase 2: Multi-Camera Setup

### Architecture

```
Camera 1 ──→ [Pi 5 #1] ──→ Local SQLite ──→
Camera 2 ──→ [Pi 5 #2] ──→ Local SQLite ──→  Cloud Dashboard
Camera 3 ──→ [Pi 5 #3] ──→ Local SQLite ──→  (Streamlit Cloud / self-hosted)
```

Each camera gets its own Pi running an independent agent. They sync to a central dashboard.

### Cloud Sync (Optional)

Add to `.env`:
```bash
SYNC_ENABLED=true
SYNC_URL=https://your-server.com/api/inspections
SYNC_INTERVAL=60  # seconds
```

## Phase 3: Anomalib Integration (Higher Accuracy)

For production accuracy, swap the built-in detector for Anomalib:

```bash
pip install anomalib

# Train EfficientAD on your customer's parts
python -c "
from anomalib.models import EfficientAd
from anomalib.data import Folder
from anomalib.engine import Engine

# Point to directory of 'good' images
datamodule = Folder(
    root='./customer_data/',
    normal_dir='good',
    abnormal_dir='defects',  # optional
    image_size=(256, 256),
    train_batch_size=32,
)

model = EfficientAd()
engine = Engine()
engine.fit(model=model, datamodule=datamodule)

# Export for edge deployment
engine.export(model=model, export_type='onnx')
"
```

Then set `MODEL_PATH` in your config to point to the exported ONNX model.

## Phase 4: MES/ERP Integration

### Connecting to Manufacturing Execution Systems

For shops using MES software (JobBOSS, ProShop, Epicor):

```python
# Example: webhook to MES on critical defect
# In roboqa/actions/controller.py

import httpx

class LineController:
    def stop_line(self, reason: str):
        # Send to MES API
        httpx.post("http://mes-server/api/hold-batch", json={
            "batch_id": self.batch_id,
            "reason": reason,
            "source": "roboqa-agent",
        })
```

### OPC-UA for PLC Communication

For direct machine control:
```bash
pip install asyncua

# Example: stop conveyor belt via PLC
# Add to controller.py
```

## Monitoring in Production

### Health Checks

The agent exposes stats via `agent.get_stats()`. Set up monitoring:

```bash
# Simple health check script (run via cron every 5 min)
python -c "
import sqlite3, sys
from datetime import datetime, timedelta

conn = sqlite3.connect('roboqa_data/roboqa.db')
cutoff = (datetime.now() - timedelta(minutes=10)).isoformat()
count = conn.execute(
    'SELECT COUNT(*) FROM inspections WHERE timestamp >= ?', (cutoff,)
).fetchone()[0]

if count == 0:
    print('ALERT: No inspections in last 10 minutes!')
    sys.exit(1)
print(f'OK: {count} inspections in last 10 minutes')
"
```

### Key Metrics to Track

- **Inspections per minute** — should be steady; drop indicates camera/compute issue
- **Defect rate** — sudden changes indicate process issues
- **False positive rate** — if rising, threshold needs adjustment
- **Agent uptime** — should be 99%+ in production

## Cost Summary

| Deployment | Hardware | Monthly SW | Total Year 1 |
|-----------|----------|------------|---------------|
| Single camera | $200 | $0 (self-hosted) | $200 |
| + Cloud dashboard | $200 | $20 (hosting) | $440 |
| + Slack alerts | $200 | $0 (free tier) | $200 |
| 3-camera setup | $600 | $20 | $840 |

Compare: Cognex In-Sight vision system starts at **$5,000-15,000 per camera** plus annual software licensing.
