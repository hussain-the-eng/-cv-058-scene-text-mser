"""Draw demo/synthetic_preview.png.

The picture is made-up text on a made-up sign. It shows what the pipeline does
and is not ICDAR data and not a result. Run it again if the detector changes:

    python -m src.make_demo
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dataset import Box
from .features import DetectionConfig, detect_words

# text, origin, scale, thickness, text colour. The top panel is light text on
# dark and the bottom panel is dark text on light, so the two polarities differ.
LINES = [
    ("OPEN DAILY", (60, 105), 1.6, 4, (240, 240, 240)),
    ("SHOP 24/7", (60, 245), 2.1, 5, (35, 35, 35)),
]


def _make_sign() -> np.ndarray:
    image = np.full((300, 700, 3), (232, 228, 220), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (680, 140), (45, 55, 70), -1)
    for text, origin, scale, thickness, color in LINES:
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    return image


def _label_boxes(shape: tuple[int, int]) -> list[Box]:
    """Tight box around each line of text, found by drawing the text alone."""
    boxes = []
    for text, origin, scale, thickness, _ in LINES:
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.putText(mask, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(cv2.findNonZero(mask))
        boxes.append(Box(x, y, x + w, y + h))
    return boxes


def _draw(axis, image, labels, predictions, title) -> None:
    for box, color in [(b, (0, 200, 0)) for b in labels] + [(b, (0, 0, 255)) for b in predictions]:
        cv2.rectangle(image, (box.x1, box.y1), (box.x2, box.y2), color, 2)
    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.set_title(title)
    axis.axis("off")


def main(output: Path = Path("demo/synthetic_preview.png")) -> None:
    image = _make_sign()
    config = DetectionConfig()
    labels = _label_boxes(image.shape[:2])
    baseline = detect_words(image, config, both_polarities=False)
    method = detect_words(image, config, both_polarities=True)
    figure, axes = plt.subplots(1, 2, figsize=(14, 3.6))
    _draw(axes[0], image.copy(), labels, baseline, f"Positive-only baseline: {len(baseline)} boxes")
    _draw(axes[1], image.copy(), labels, method, f"Dual-polarity method: {len(method)} boxes")
    figure.suptitle("Made-up sign. Green: label I drew. Red: MSER detections. Not ICDAR, not a result.", fontsize=9)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
