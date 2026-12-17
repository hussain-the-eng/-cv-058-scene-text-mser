from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FEATURE_NAMES = (
    "log_aspect",
    "relative_height",
    "solidity",
    "extent",
    "stroke_height_ratio",
    "stroke_variation",
    "holes",
    "perimeter_ratio",
)


def feature_vector(candidate, image_height: int) -> list[float]:
    """Turn one MSER region into the numbers the classifier reads."""
    box = candidate.box
    width = max(1, box.width)
    height = max(1, box.height)
    return [
        math.log(width / height),
        height / max(1, image_height),
        candidate.solidity,
        candidate.extent,
        candidate.stroke_width / height,
        candidate.stroke_variation,
        float(candidate.holes),
        candidate.perimeter_ratio,
    ]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


@dataclass
class CharClassifier:
    """Logistic regression: is this MSER region a character or not?

    It is plain numpy on purpose. The saved model is a small JSON file with
    one weight per feature, so it can be opened and explained.
    """

    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray
    threshold: float = 0.5
    training: dict = field(default_factory=dict)

    def score(self, features: np.ndarray) -> np.ndarray:
        data = np.asarray(features, dtype=np.float64).reshape(-1, len(self.weights))
        return _sigmoid(((data - self.mean) / self.std) @ self.weights + self.bias)

    def to_dict(self) -> dict:
        return {
            "format": 1,
            "type": "logistic_regression",
            "features": list(FEATURE_NAMES),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights": self.weights.tolist(),
            "bias": float(self.bias),
            "threshold": float(self.threshold),
            "training": self.training,
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict) -> "CharClassifier":
        if list(data.get("features", [])) != list(FEATURE_NAMES):
            raise ValueError("This model was trained with a different feature list")
        return cls(
            weights=np.asarray(data["weights"], dtype=np.float64),
            bias=float(data["bias"]),
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
            threshold=float(data.get("threshold", 0.5)),
            training=dict(data.get("training", {})),
        )

    @classmethod
    def load(cls, path: Path) -> "CharClassifier":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def train_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    l2: float = 0.01,
    iterations: int = 100,
    threshold: float = 0.5,
    training: dict | None = None,
) -> CharClassifier:
    """Fit the classifier with Newton's method and a small L2 penalty.

    Both classes get equal total weight, because non-characters outnumber
    characters by a lot in real photos.
    """
    data = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.float64)
    if data.ndim != 2 or len(data) != len(target):
        raise ValueError("features and labels do not line up")
    if not np.isfinite(data).all():
        raise ValueError("Some feature values are not finite numbers")
    positives = float(target.sum())
    negatives = float(len(target) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("Training needs both character and non-character regions")

    mean = data.mean(axis=0)
    std = data.std(axis=0)
    std[std < 1e-6] = 1.0
    design = np.hstack([(data - mean) / std, np.ones((len(data), 1))])
    sample_weight = np.where(target == 1, len(target) / (2 * positives), len(target) / (2 * negatives))

    penalty = np.full(design.shape[1], l2)
    penalty[-1] = 1e-8  # the bias is not shrunk, this only keeps the matrix solvable
    solution = np.zeros(design.shape[1])
    for _ in range(iterations):
        probability = _sigmoid(design @ solution)
        gradient = design.T @ (sample_weight * (probability - target)) / len(target) + penalty * solution
        curvature = (design.T * (sample_weight * probability * (1 - probability))) @ design / len(target)
        curvature += np.diag(penalty)
        step = np.linalg.solve(curvature, gradient)
        norm = float(np.linalg.norm(step))
        if norm > 5.0:
            step *= 5.0 / norm
        solution -= step
        if norm < 1e-8:
            break
    return CharClassifier(
        weights=solution[:-1],
        bias=float(solution[-1]),
        mean=mean,
        std=std,
        threshold=threshold,
        training=training or {},
    )


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    average_rank = np.cumsum(counts) - (counts - 1) / 2.0  # tied scores share a rank
    ranks = average_rank[inverse]
    return float((ranks[labels].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def region_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels).astype(bool)
    predicted = np.asarray(scores) >= threshold
    true_positive = int((predicted & labels).sum())
    false_positive = int((predicted & ~labels).sum())
    false_negative = int((~predicted & labels).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f_measure = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "regions": int(len(labels)),
        "character_regions": int(labels.sum()),
        "precision": precision,
        "recall": recall,
        "f_measure": f_measure,
        "auc": roc_auc(scores, labels),
        "threshold": float(threshold),
    }
