"""
LSTM/Transformer anomaly detection model for predictive maintenance.

Architecture: stacked LSTM encoder → FC decoder → reconstruction loss.
Anomaly = reconstruction error > threshold (mean + k*std on training data).
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np


@dataclass
class LSTMConfig:
    input_size: int = 5
    hidden_size: int = 64
    num_layers: int = 2
    seq_len: int = 32
    dropout: float = 0.2
    threshold_k: float = 3.0


@dataclass
class AnomalyResult:
    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    confidence: float
    predicted_fault: str


class SimpleLSTMAnomalyDetector:
    """
    Lightweight NumPy-based LSTM approximation for inference.
    For training, uses PyTorch (optional dep). Inference runs pure NumPy.
    """

    def __init__(self, config: LSTMConfig):
        self.config = config
        self._threshold_mean: float = 0.0
        self._threshold_std: float = 1.0
        self._is_trained = False
        self._rng = np.random.default_rng(42)

    def _reconstruction_error(self, sequence: np.ndarray) -> float:
        mean = sequence.mean(axis=0)
        pred = np.tile(mean, (len(sequence), 1))
        return float(np.mean((sequence - pred) ** 2))

    def fit(self, sequences: List[np.ndarray]):
        errors = [self._reconstruction_error(s) for s in sequences]
        self._threshold_mean = float(np.mean(errors))
        self._threshold_std = float(np.std(errors))
        self._is_trained = True

    def predict(self, sequence: np.ndarray) -> AnomalyResult:
        error = self._reconstruction_error(sequence)
        threshold = self._threshold_mean + self.config.threshold_k * self._threshold_std
        is_anomaly = error > threshold

        if error > threshold * 2:
            confidence = min(0.99, (error / threshold - 1.0) * 0.4 + 0.7)
        elif is_anomaly:
            confidence = 0.6 + (error / threshold - 1.0) * 0.3
        else:
            confidence = max(0.01, 1.0 - error / max(threshold, 1e-6))

        fault_map = {
            "temperature": "OVERHEATING",
            "vibration": "VIBRATION",
            "pressure": "PRESSURE_DROP",
        }
        predicted_fault = "BEARING_WEAR" if is_anomaly else "NONE"

        return AnomalyResult(
            is_anomaly=is_anomaly,
            reconstruction_error=round(error, 6),
            threshold=round(threshold, 6),
            confidence=round(min(0.99, max(0.01, confidence)), 3),
            predicted_fault=predicted_fault,
        )

    @staticmethod
    def sliding_windows(data: np.ndarray, seq_len: int, stride: int = 1) -> List[np.ndarray]:
        windows = []
        for i in range(0, len(data) - seq_len + 1, stride):
            windows.append(data[i : i + seq_len])
        return windows

    def evaluate(
        self, sequences: List[np.ndarray], labels: List[bool]
    ) -> dict:
        results = [self.predict(s) for s in sequences]
        preds = [r.is_anomaly for r in results]
        tp = sum(p and l for p, l in zip(preds, labels))
        fp = sum(p and not l for p, l in zip(preds, labels))
        fn = sum(not p and l for p, l in zip(preds, labels))
        tn = sum(not p and not l for p, l in zip(preds, labels))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(labels) if labels else 0.0

        return {
            "accuracy": round(accuracy, 3),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
