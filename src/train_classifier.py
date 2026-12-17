from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from .classifier import CharClassifier, FEATURE_NAMES, feature_vector, region_metrics, train_logistic
from .dataset import Box, Sample, discover_samples, parse_annotation_file
from .features import DetectionConfig, collect_training_regions, passes_hand_filters

POSITIVE_INSIDE = 0.8  # share of the region that must sit inside a word box
NEGATIVE_INSIDE = 0.1  # at most this much overlap with any word box
HEIGHT_RANGE = (0.4, 1.2)  # region height compared with the word box height


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def _inside_share(region: Box, word: Box) -> float:
    width = min(region.x2, word.x2) - max(region.x1, word.x1)
    height = min(region.y2, word.y2) - max(region.y1, word.y1)
    area = max(1, region.width * region.height)
    return max(0, width) * max(0, height) / area


def label_region(region: Box, words: list[Box], ignored: list[Box]) -> int:
    """1 = character, 0 = not a character, -1 = unclear, left out of training."""
    if any(_inside_share(region, box) >= NEGATIVE_INSIDE for box in ignored):
        return -1
    best_share = 0.0
    best_word = None
    for word in words:
        share = _inside_share(region, word)
        if share > best_share:
            best_share, best_word = share, word
    if best_word is not None and best_share >= POSITIVE_INSIDE:
        ratio = region.height / max(1, best_word.height)
        return 1 if HEIGHT_RANGE[0] <= ratio <= HEIGHT_RANGE[1] else -1
    return 0 if best_share < NEGATIVE_INSIDE else -1


def build_table(samples: list[Sample], config: DetectionConfig) -> dict[str, np.ndarray]:
    rows: list[list[float]] = []
    labels: list[int] = []
    hand: list[bool] = []
    skipped = 0
    for sample in samples:
        image = read_image(sample.image_path)
        if image is None or sample.annotation_path is None:
            skipped += 1
            continue
        words, ignored = parse_annotation_file(sample.annotation_path)
        image_height = image.shape[0]
        for candidate in collect_training_regions(image, config):
            label = label_region(candidate.box, words, ignored)
            if label < 0:
                continue
            rows.append(feature_vector(candidate, image_height))
            labels.append(label)
            hand.append(passes_hand_filters(candidate, config))
    return {
        "features": np.array(rows, dtype=np.float64).reshape(-1, len(FEATURE_NAMES)),
        "labels": np.array(labels, dtype=np.int64),
        "hand_filter": np.array(hand, dtype=bool),
        "skipped_images": np.array([skipped]),
    }


def split_samples(samples: list[Sample], validation_fraction: float, seed: int) -> tuple[list[Sample], list[Sample]]:
    order = np.random.default_rng(seed).permutation(len(samples))
    validation_count = max(1, round(len(samples) * validation_fraction))
    validation = [samples[index] for index in order[:validation_count]]
    training = [samples[index] for index in order[validation_count:]]
    return training, validation


def train_model(
    samples: list[Sample],
    config: DetectionConfig,
    validation_fraction: float = 0.2,
    seed: int = 7,
    l2: float = 0.01,
    extra_info: dict | None = None,
) -> tuple[CharClassifier, dict]:
    labelled = [sample for sample in samples if sample.annotation_path is not None]
    if len(labelled) < 5:
        raise ValueError(f"Need at least 5 images with annotations, found {len(labelled)}")
    training, validation = split_samples(labelled, validation_fraction, seed)
    train_table = build_table(training, config)
    validation_table = build_table(validation, config)
    labels = train_table["labels"]
    if labels.sum() == 0 or labels.sum() == len(labels):
        raise ValueError("The training images gave no character regions or no non-character regions")

    info = {
        "trained_on": date.today().isoformat(),
        "training_images": len(training),
        "validation_images": len(validation),
        "training_regions": int(len(labels)),
        "training_character_regions": int(labels.sum()),
        "seed": seed,
        "l2": l2,
        "delta": config.delta,
        "max_variation": config.max_variation,
    }
    info.update(extra_info or {})
    model = train_logistic(train_table["features"], labels, l2=l2, training=info)

    validation_scores = model.score(validation_table["features"])
    validation_labels = validation_table["labels"]
    hand_decision = validation_table["hand_filter"].astype(float)
    report = {
        "what_this_is": "Region-level check: is each MSER region a character or not? Not the word-level dataset score.",
        "training": info,
        "validation_trained_classifier": region_metrics(validation_scores, validation_labels, model.threshold),
        "validation_hand_filters": region_metrics(hand_decision, validation_labels, 0.5),
        "weights": {name: float(value) for name, value in zip(FEATURE_NAMES, model.weights)},
    }
    model.training = {**info, "validation": report["validation_trained_classifier"]}
    return model, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MSER character classifier on labelled scene-text images.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/char_classifier.json"))
    parser.add_argument("--delta", type=int, default=5)
    parser.add_argument("--max-variation", type=float, default=0.25)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--l2", type=float, default=0.01)
    parser.add_argument("--limit", type=int, default=0, help="Use the first N labelled images; 0 means all")
    args = parser.parse_args()

    samples = [sample for sample in discover_samples(args.images, args.annotations) if sample.annotation_path]
    if args.limit > 0:
        samples = samples[: args.limit]
    config = DetectionConfig(delta=args.delta, max_variation=args.max_variation)
    model, report = train_model(
        samples,
        config,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        l2=args.l2,
        extra_info={"images_folder": args.images.name},
    )
    model.save(args.output)
    report_path = args.output.with_name("training_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    trained = report["validation_trained_classifier"]
    hand = report["validation_hand_filters"]
    print(f"Trained on {report['training']['training_images']} images, checked on {report['training']['validation_images']}.")
    print(f"Validation regions   precision  recall  F-measure   AUC")
    print(f"  hand-set filters   {hand['precision']:.3f}      {hand['recall']:.3f}   {hand['f_measure']:.3f}")
    auc = "n/a" if trained["auc"] is None else f"{trained['auc']:.3f}"
    print(f"  trained model      {trained['precision']:.3f}      {trained['recall']:.3f}   {trained['f_measure']:.3f}       {auc}")
    print(f"Model saved to {args.output}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
