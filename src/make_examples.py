"""Write the example set: 30 generated sign pictures with their word boxes.

The pictures are made up. They are not ICDAR and not results. The dashboard
lets me click through them and compare the detector's boxes with the labels.

    python -m src.make_examples
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dataset import parse_annotation_file
from .evaluate import _draw_boxes, match_counts
from .features import DetectionConfig, detect_words
from .synthetic import make_sign

COUNT = 30
SEED = 2026


def main(folder: Path = Path("examples")) -> None:
    images = folder / "images"
    labels = folder / "ground_truth"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for number in range(1, COUNT + 1):
        image, words = make_sign(rng)
        while not words:  # every example needs at least one labelled word
            image, words = make_sign(rng)
        name = f"sign_{number:02d}"
        cv2.imwrite(str(images / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = [f'{x1} {y1} {x2} {y2} "{text}"' for x1, y1, x2, y2, text in words]
        (labels / f"gt_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {COUNT} example pictures to {folder}")
    draw_overview(folder)


def draw_overview(folder: Path) -> None:
    """One picture with all 30 examples: green is the label, red is the detector."""
    config = DetectionConfig()
    figure, axes = plt.subplots(6, 5, figsize=(15, 13))
    found_total = label_total = box_total = 0
    for axis, path in zip(axes.flat, sorted((folder / "images").glob("*.jpg"))):
        image = cv2.imread(str(path))
        truth, ignored = parse_annotation_file(folder / "ground_truth" / f"gt_{path.stem}.txt")
        boxes = detect_words(image, config, both_polarities=True)
        true_positive, _, _ = match_counts(boxes, truth, ignored)
        found_total += true_positive
        label_total += len(truth)
        box_total += len(boxes)
        _draw_boxes(image, truth, (0, 200, 0))
        _draw_boxes(image, boxes, (0, 0, 255))
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(f"{path.stem}: {true_positive} of {len(truth)} words", fontsize=9)
        axis.axis("off")
    figure.suptitle(
        "Example set (generated, not ICDAR, not a result). Green: label. Red: detector without training. "
        f"{found_total} of {label_total} labelled words found, {box_total} boxes drawn.",
        fontsize=10,
    )
    figure.tight_layout()
    figure.savefig(folder / "overview.png", dpi=80, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {folder / 'overview.png'}: {found_total} of {label_total} labelled words found, {box_total} boxes")


if __name__ == "__main__":
    main()
