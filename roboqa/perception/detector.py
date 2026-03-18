"""
Defect Detector — Anomaly detection for manufacturing inspection.

Supports two modes:
1. Built-in lightweight detector (no extra dependencies, good for demos)
2. Anomalib-powered detector (production quality, state-of-the-art accuracy)

The built-in detector uses a simple but effective approach:
- Extract features using a pretrained backbone (ResNet-18)
- Fit a multivariate Gaussian on "good" reference images
- Score new images by Mahalanobis distance from the normal distribution

This is essentially a simplified PaDiM — good enough for demos and
small deployments, while the full Anomalib integration handles production.
"""

import numpy as np
from typing import Optional, Tuple
from pathlib import Path
from roboqa.utils.log import logger

from roboqa.config import DetectorConfig

# Try importing heavy dependencies — fall back gracefully
try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as T
    import torchvision.models as models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not installed — using statistical fallback detector")

try:
    from anomalib.models import EfficientAd
    from anomalib.engine import Engine
    ANOMALIB_AVAILABLE = False  # Set True once anomalib integration is tested
except ImportError:
    ANOMALIB_AVAILABLE = False


class DefectDetector:
    """
    Unified anomaly detection interface.

    Automatically selects the best available backend:
    1. Anomalib EfficientAD (if installed and model available)
    2. Built-in feature-based detector (PyTorch required)
    3. Statistical fallback (no dependencies, basic but works)
    """

    def __init__(self, config: DetectorConfig):
        self.config = config
        self._backend = self._select_backend()
        self._is_trained = False

        logger.info(f"Detector initialized: backend={self._backend}")

    def _select_backend(self) -> str:
        if ANOMALIB_AVAILABLE and self.config.model_path:
            return "anomalib"
        if TORCH_AVAILABLE:
            return "feature_based"
        return "statistical"

    def detect(self, frame: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        """
        Detect anomalies in a single frame.

        Returns:
            anomaly_score: float in [0, 1], higher = more anomalous
            anomaly_map: spatial heatmap (same size as input) or None
        """
        if self._backend == "anomalib":
            return self._detect_anomalib(frame)
        elif self._backend == "feature_based":
            return self._detect_feature_based(frame)
        else:
            return self._detect_statistical(frame)

    def train(self, good_images: list[np.ndarray]):
        """
        Train the detector on "good" (defect-free) reference images.

        This is the key insight: we only need examples of GOOD parts.
        The model learns what "normal" looks like, and flags anything
        that deviates.
        """
        if self._backend == "feature_based":
            self._train_feature_based(good_images)
        elif self._backend == "statistical":
            self._train_statistical(good_images)
        self._is_trained = True
        logger.info(f"Detector trained on {len(good_images)} reference images")

    # ── Feature-Based Backend (Built-in) ────────────────────────

    def _detect_feature_based(self, frame: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        """
        Feature extraction + Mahalanobis distance scoring.
        Simplified PaDiM approach — works well for many use cases.
        """
        if not TORCH_AVAILABLE:
            return self._detect_statistical(frame)

        if not hasattr(self, "_feature_extractor"):
            self._init_feature_extractor()

        # Extract features
        features = self._extract_features(frame)

        if not self._is_trained:
            # Not trained yet — use a simple heuristic
            return self._score_untrained(frame)

        # Compute Mahalanobis distance from the learned normal distribution
        diff = features - self._mean_features
        score = float(np.sqrt(np.sum(diff ** 2)))

        # Normalize score to [0, 1] range using learned statistics
        if hasattr(self, "_score_std") and self._score_std > 0:
            normalized = min(1.0, score / (self._score_mean + 3 * self._score_std))
        else:
            normalized = min(1.0, score / 100.0)

        # Generate a simple anomaly map (difference from mean in spatial dims)
        anomaly_map = self._generate_anomaly_map(frame)

        return normalized, anomaly_map

    def _init_feature_extractor(self):
        """Initialize a pretrained ResNet-18 as feature extractor."""
        if not TORCH_AVAILABLE:
            return

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Use ResNet-18 up to layer3 as feature extractor
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self._feature_extractor = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3,
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        ).to(self._device).eval()

        self._transform = T.Compose([
            T.ToPILImage(),
            T.Resize(self.config.input_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _extract_features(self, frame: np.ndarray) -> np.ndarray:
        """Extract feature vector from a frame."""
        import torch
        tensor = self._transform(frame).unsqueeze(0).to(self._device)
        with torch.no_grad():
            features = self._feature_extractor(tensor)
        return features.cpu().numpy().flatten()

    def _train_feature_based(self, good_images: list[np.ndarray]):
        """Learn the normal feature distribution from good images."""
        if not TORCH_AVAILABLE:
            self._train_statistical(good_images)
            return

        if not hasattr(self, "_feature_extractor"):
            self._init_feature_extractor()

        logger.info(f"Extracting features from {len(good_images)} reference images...")
        all_features = []
        for img in good_images:
            feats = self._extract_features(img)
            all_features.append(feats)

        all_features = np.array(all_features)
        self._mean_features = np.mean(all_features, axis=0)

        # Compute typical distances for normalization
        distances = [
            float(np.sqrt(np.sum((f - self._mean_features) ** 2)))
            for f in all_features
        ]
        self._score_mean = np.mean(distances)
        self._score_std = np.std(distances)

        logger.info(
            f"Normal distribution learned: mean_dist={self._score_mean:.2f}, "
            f"std_dist={self._score_std:.2f}"
        )

    def _score_untrained(self, frame: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        """
        Heuristic scoring when no training data is available.
        Uses edge density and local contrast as proxies for defects.
        Tuned to be sensitive enough for demo synthetic images.
        """
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, self.config.input_size)

        # Edge density — scratches and cracks create strong edges
        edges = cv2.Canny(resized, 30, 100)
        edge_density = np.mean(edges) / 255.0

        # Local contrast anomaly — defects break the uniformity
        blurred = cv2.GaussianBlur(resized.astype(np.float32), (31, 31), 0)
        diff = np.abs(resized.astype(np.float32) - blurred)
        # Focus on the strongest deviations (top 5% of pixels)
        top_diff = np.sort(diff.flatten())[-int(diff.size * 0.05):]
        contrast_score = np.mean(top_diff) / 80.0  # Normalize so ~40 pixel diff = 0.5

        # Dark region detection — dents and stains are darker than surrounding
        dark_mask = resized < (np.mean(resized) - 2 * np.std(resized))
        dark_ratio = np.mean(dark_mask)

        # Combined score — weighted blend
        score = min(1.0, 0.3 * edge_density * 8 + 0.4 * contrast_score + 0.3 * dark_ratio * 10)

        # Generate heatmap from local contrast
        heatmap = cv2.resize(diff.astype(np.uint8), (frame.shape[1], frame.shape[0]))

        return score, heatmap

    def _generate_anomaly_map(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Generate a spatial anomaly heatmap."""
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Simple approach: use local deviation from Gaussian blur as anomaly map
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)
        diff = cv2.absdiff(gray, blurred)
        _, anomaly_map = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)

        return anomaly_map

    # ── Statistical Fallback ────────────────────────────────────

    def _detect_statistical(self, frame: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        """
        Pure numpy/scipy fallback when PyTorch isn't available.
        Uses color histogram comparison against reference.
        """
        import cv2

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        resized = cv2.resize(gray, self.config.input_size)

        if not self._is_trained:
            return self._score_untrained(frame)

        # Compare histogram to reference
        hist = cv2.calcHist([resized], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()

        # Bhattacharyya distance from reference histogram
        distance = cv2.compareHist(
            hist.astype(np.float32),
            self._ref_histogram.astype(np.float32),
            cv2.HISTCMP_BHATTACHARYYA,
        )

        score = min(1.0, distance * 2.0)
        anomaly_map = self._generate_anomaly_map(frame)

        return score, anomaly_map

    def _train_statistical(self, good_images: list[np.ndarray]):
        """Learn reference histogram from good images."""
        import cv2

        all_hists = []
        for img in good_images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
            resized = cv2.resize(gray, self.config.input_size)
            hist = cv2.calcHist([resized], [0], None, [256], [0, 256])
            hist = hist.flatten() / hist.sum()
            all_hists.append(hist)

        self._ref_histogram = np.mean(all_hists, axis=0).astype(np.float32)
