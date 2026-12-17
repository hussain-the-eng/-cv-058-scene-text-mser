"""Check that the training and evaluation code runs from start to finish.

This makes small made-up sign images in a temporary folder, trains on some of
them and evaluates on the rest. It tests the code, nothing else. The numbers
it prints say nothing about real photos. It saves nothing into results/ or
models/ and the temporary folder is deleted at the end.
"""
from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .classifier import CharClassifier
from .dataset import discover_samples
from .evaluate import evaluate_dataset
from .features import DetectionConfig
from .train_classifier import train_model

WORDS = ["OPEN", "SHOP", "CAFE", "TAXI", "SALE", "HOTEL", "PIZZA", "BAKERY", "MARKET", "EXIT", "BOOKS", "PARK", "FOOD", "STORE"]
FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
]


def _make_sign(rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[int, int, int, int, str]]]:
    height, width = 320, 480
    light_background = rng.random() < 0.5
    background = int(rng.integers(190, 245)) if light_background else int(rng.integers(15, 70))
    ink = int(rng.integers(10, 60)) if light_background else int(rng.integers(200, 250))
    color = rng.integers(-20, 21, size=3)
    image = np.clip(np.full((height, width, 3), background) + color, 0, 255).astype(np.uint8)

    # things that are not letters, so the classifier has something to reject
    for _ in range(int(rng.integers(3, 8))):
        shade = int(rng.integers(0, 255))
        kind = int(rng.integers(0, 3))
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        if kind == 0:
            cv2.rectangle(image, (x, y), (x + int(rng.integers(10, 90)), y + int(rng.integers(10, 60))), (shade,) * 3, -1)
        elif kind == 1:
            cv2.circle(image, (x, y), int(rng.integers(6, 40)), (shade,) * 3, int(rng.integers(1, 5)))
        else:
            cv2.line(image, (x, y), (int(rng.integers(0, width)), int(rng.integers(0, height))), (shade,) * 3, int(rng.integers(1, 4)))

    words: list[tuple[int, int, int, int, str]] = []
    occupied: list[tuple[int, int, int, int]] = []
    for _ in range(int(rng.integers(1, 4))):
        text = str(rng.choice(WORDS))
        font = int(rng.choice(FONTS))
        scale = float(rng.uniform(0.9, 2.2))
        thickness = int(rng.integers(2, 5))
        (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
        if text_width >= width - 20:
            continue
        x = int(rng.integers(8, width - text_width - 8))
        y = int(rng.integers(text_height + 8, height - 12))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(mask, text, (x, y), font, scale, 255, thickness, cv2.LINE_AA)
        points = cv2.findNonZero(mask)
        if points is None:
            continue
        bx, by, bw, bh = cv2.boundingRect(points)
        pad = 6
        if any(not (bx + bw + pad < ox or ox + ow + pad < bx or by + bh + pad < oy or oy + oh + pad < by) for ox, oy, ow, oh in occupied):
            continue
        occupied.append((bx, by, bw, bh))
        cv2.putText(image, text, (x, y), font, scale, (ink,) * 3, thickness, cv2.LINE_AA)
        words.append((bx, by, bx + bw, by + bh, text))

    noise = rng.normal(0, 4, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8), words


def _write_set(folder: Path, count: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    (folder / "images").mkdir(parents=True)
    (folder / "gt").mkdir(parents=True)
    for index in range(1, count + 1):
        image, words = _make_sign(rng)
        cv2.imwrite(str(folder / "images" / f"sign_{index}.png"), image)
        lines = [f'{x1} {y1} {x2} {y2} "{text}"' for x1, y1, x2, y2, text in words]
        (folder / "gt" / f"gt_sign_{index}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    config = DetectionConfig()
    with tempfile.TemporaryDirectory(prefix="cv058_smoke_") as temp:
        root = Path(temp)
        _write_set(root / "train", 60, seed=1)
        _write_set(root / "test", 25, seed=2)

        train_samples = discover_samples(root / "train" / "images", root / "train" / "gt")
        model, report = train_model(train_samples, config, extra_info={"synthetic": True})
        model_path = root / "model.json"
        model.save(model_path)
        model = CharClassifier.load(model_path)  # also checks that save and load agree

        test_samples = discover_samples(root / "test" / "images", root / "test" / "gt")
        results = evaluate_dataset(
            test_samples,
            config,
            root / "unused",
            save_artifacts=False,
            classifier=model,
        )

    print()
    print("=" * 70)
    print("SMOKE TEST ON MADE-UP IMAGES. THESE ARE NOT RESULTS FOR THE PROJECT.")
    print("=" * 70)
    hand = report["validation_hand_filters"]
    trained = report["validation_trained_classifier"]
    print(f"Region check on {report['training']['validation_images']} held-out made-up images")
    print(f"  hand-set filters  precision {hand['precision']:.3f}  recall {hand['recall']:.3f}")
    print(f"  trained model     precision {trained['precision']:.3f}  recall {trained['recall']:.3f}  AUC {trained['auc']:.3f}")
    print(f"Word check on {results['images_with_annotations']} other made-up images")
    for name, values in results["methods"].items():
        print(f"  {name:24s} precision {values['precision']:.3f}  recall {values['recall']:.3f}  F {values['f_measure']:.3f}")
    print("Nothing was saved. Real numbers need the ICDAR images (see README).")

    assert trained["auc"] is not None and trained["auc"] > 0.5, "the classifier learned nothing"
    assert "dual_polarity_trained" in results["methods"]
    assert replace(config, classifier=model).classifier is model


if __name__ == "__main__":
    main()
