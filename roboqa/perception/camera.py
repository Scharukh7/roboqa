"""
Camera Source — Handles webcam, image files, directories, and video streams.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from roboqa.utils.log import logger

from roboqa.config import CameraConfig


class CameraSource:
    """
    Unified camera interface. Supports:
    - Webcam (source="0", "1", etc.)
    - Image directory (source="/path/to/images/")
    - Single image (source="/path/to/image.jpg")
    - RTSP stream (source="rtsp://...")
    - Demo mode (source="demo") — generates synthetic test images
    """

    def __init__(self, config: CameraConfig):
        self.config = config
        self._cap = None
        self._image_paths: list[Path] = []
        self._image_index = 0
        self._mode = self._detect_mode(config.source)

        if self._mode == "camera":
            self._init_camera()
        elif self._mode == "directory":
            self._init_directory()
        elif self._mode == "demo":
            logger.info("Camera in demo mode — generating synthetic images")

        logger.info(f"Camera initialized: mode={self._mode}, source={config.source}")

    def _detect_mode(self, source: str) -> str:
        if source == "demo":
            return "demo"
        if source.isdigit():
            return "camera"
        if source.startswith("rtsp://") or source.startswith("http://"):
            return "camera"
        path = Path(source)
        if path.is_dir():
            return "directory"
        if path.is_file():
            return "file"
        return "demo"

    def _init_camera(self):
        source = int(self.config.source) if self.config.source.isdigit() else self.config.source
        self._cap = cv2.VideoCapture(source)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
            logger.info(f"Camera opened: {self.config.width}x{self.config.height}@{self.config.fps}fps")
        else:
            logger.warning(f"Could not open camera {self.config.source}, falling back to demo mode")
            self._mode = "demo"

    def _init_directory(self):
        path = Path(self.config.source)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        self._image_paths = sorted(
            [p for p in path.iterdir() if p.suffix.lower() in extensions]
        )
        if not self._image_paths:
            logger.warning(f"No images found in {path}, falling back to demo mode")
            self._mode = "demo"
        else:
            logger.info(f"Loaded {len(self._image_paths)} images from {path}")

    def capture(self) -> Optional[np.ndarray]:
        """Capture a single frame from the configured source."""

        if self._mode == "camera":
            return self._capture_camera()
        elif self._mode == "directory":
            return self._capture_directory()
        elif self._mode == "file":
            return self._capture_file()
        elif self._mode == "demo":
            return self._capture_demo()
        return None

    def _capture_camera(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, frame = self._cap.read()
        if not ret:
            return None
        return cv2.resize(frame, (self.config.width, self.config.height))

    def _capture_directory(self) -> Optional[np.ndarray]:
        if not self._image_paths:
            return None
        path = self._image_paths[self._image_index % len(self._image_paths)]
        self._image_index += 1
        frame = cv2.imread(str(path))
        if frame is None:
            return None
        return cv2.resize(frame, (self.config.width, self.config.height))

    def _capture_file(self) -> Optional[np.ndarray]:
        frame = cv2.imread(self.config.source)
        if frame is None:
            return None
        return cv2.resize(frame, (self.config.width, self.config.height))

    def _capture_demo(self) -> Optional[np.ndarray]:
        """Generate a synthetic test image with random anomalies."""
        h, w = self.config.height, self.config.width

        # Base: a "metal surface" with slight texture
        rng = np.random.default_rng()
        base_color = rng.integers(160, 200)
        frame = np.full((h, w, 3), base_color, dtype=np.uint8)

        # Add subtle texture (simulates brushed metal)
        noise = rng.integers(-15, 15, (h, w, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 40% chance: add a synthetic defect (stronger contrast for detection)
        if rng.random() < 0.4:
            # Scale defect parameters to image size
            margin = max(5, min(w, h) // 8)
            max_radius = max(3, min(w, h) // 5)
            max_line = max(10, min(w, h) // 3)

            defect_type = rng.choice(["scratch", "scratch", "dent", "stain"])

            if defect_type == "scratch":
                x1 = int(rng.integers(margin, max(margin + 1, w - margin)))
                y1 = int(rng.integers(margin, max(margin + 1, h - margin)))
                x2 = x1 + int(rng.integers(-max_line, max_line))
                y2 = y1 + int(rng.integers(-max_line, max_line))
                c = int(rng.integers(10, 50))
                cv2.line(frame, (x1, y1), (x2, y2), (c, c, c), int(rng.integers(2, 5)))

            elif defect_type == "dent":
                cx = int(rng.integers(margin, max(margin + 1, w - margin)))
                cy = int(rng.integers(margin, max(margin + 1, h - margin)))
                radius = int(rng.integers(max(2, max_radius // 2), max(3, max_radius)))
                c = int(rng.integers(30, 80))
                cv2.circle(frame, (cx, cy), radius, (c, c, c), -1)

            elif defect_type == "stain":
                cx = int(rng.integers(margin, max(margin + 1, w - margin)))
                cy = int(rng.integers(margin, max(margin + 1, h - margin)))
                ax1 = int(rng.integers(max(2, max_radius // 3), max(3, max_radius)))
                ax2 = int(rng.integers(max(2, max_radius // 4), max(3, max_radius - 2)))
                angle = int(rng.integers(0, 180))
                c = int(rng.integers(40, 90))
                cv2.ellipse(frame, (cx, cy), (ax1, ax2), angle, 0, 360, (c, c, c), -1)

        return frame

    def release(self):
        """Release camera resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
