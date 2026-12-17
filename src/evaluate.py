from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .classifier import CharClassifier
from .dataset import Box, Sample, discover_samples, parse_annotation_file
from .features import DetectionConfig, detect_words, intersection_over_union


def match_counts(
    predictions: list[Box],
    ground_truth: list[Box],
    ignored_ground_truth: list[Box],
    threshold: float = 0.5,
) -> tuple[int, int, int]:
    predictions = [
        prediction
        for prediction in predictions
        if not any(intersection_over_union(prediction, ignored) >= threshold for ignored in ignored_ground_truth)
    ]
    pairs = sorted(
        (
            (intersection_over_union(prediction, truth), prediction_index, truth_index)
            for prediction_index, prediction in enumerate(predictions)
            for truth_index, truth in enumerate(ground_truth)
        ),
        reverse=True,
    )
    matched_predictions: set[int] = set()
    matched_truth: set[int] = set()
    for overlap, prediction_index, truth_index in pairs:
        if overlap < threshold:
            break
        if prediction_index in matched_predictions or truth_index in matched_truth:
            continue
        matched_predictions.add(prediction_index)
        matched_truth.add(truth_index)
    true_positive = len(matched_predictions)
    return true_positive, len(predictions) - true_positive, len(ground_truth) - true_positive


def _metrics(counts: tuple[int, int, int]) -> dict[str, float | int]:
    true_positive, false_positive, false_negative = counts
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f_measure = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f_measure": f_measure,
    }


def _draw_boxes(image, boxes: list[Box], color: tuple[int, int, int]) -> None:
    for box in boxes:
        cv2.rectangle(image, (box.x1, box.y1), (box.x2, box.y2), color, 2)


def evaluate_dataset(
    samples: list[Sample],
    config: DetectionConfig,
    output_dir: Path,
    limit: int = 0,
    save_artifacts: bool = True,
    classifier: CharClassifier | None = None,
    classifier_threshold: float | None = None,
) -> dict[str, object]:
    labelled = [sample for sample in samples if sample.annotation_path is not None]
    if limit > 0:
        labelled = labelled[:limit]
    if not labelled:
        raise ValueError("No images have matched annotations. Check the image and annotation directories.")

    counts = {"positive_only_baseline": [0, 0, 0], "dual_polarity_method": [0, 0, 0]}
    trained_config = None
    if classifier is not None:
        counts["dual_polarity_trained"] = [0, 0, 0]
        trained_config = replace(
            config,
            classifier=classifier,
            classifier_threshold=classifier.threshold if classifier_threshold is None else classifier_threshold,
        )
    rows: list[dict[str, object]] = []
    examples: list[tuple[str, object, list[Box], list[Box], list[Box], list[Box]]] = []
    unreadable = 0

    for sample in labelled:
        image = cv2.imread(str(sample.image_path))
        if image is None:
            unreadable += 1
            continue
        ground_truth, ignored = parse_annotation_file(sample.annotation_path)
        baseline = detect_words(image, config, both_polarities=False)
        method = detect_words(image, config, both_polarities=True)
        trained = detect_words(image, trained_config, both_polarities=True) if trained_config else []
        runs = [("positive_only_baseline", baseline), ("dual_polarity_method", method)]
        if trained_config:
            runs.append(("dual_polarity_trained", trained))
        for name, predictions in runs:
            sample_counts = match_counts(predictions, ground_truth, ignored)
            counts[name] = [old + new for old, new in zip(counts[name], sample_counts)]
            if save_artifacts:
                for prediction in predictions:
                    rows.append(
                        {
                            "image": sample.image_path.name,
                            "method": name,
                            "x1": prediction.x1,
                            "y1": prediction.y1,
                            "x2": prediction.x2,
                            "y2": prediction.y2,
                        }
                    )
        if save_artifacts and len(examples) < 6:
            examples.append((sample.image_path.name, image.copy(), ground_truth, method, baseline, trained))

    results: dict[str, object] = {
        "evaluation": "micro precision, recall, and F-measure; one-to-one greedy matching at IoU >= 0.5",
        "images_with_annotations": len(labelled) - unreadable,
        "unreadable_images": unreadable,
        "settings": {
            "delta": config.delta,
            "max_variation": config.max_variation,
            "min_area": config.min_area,
            "max_area": config.max_area,
        },
        "methods": {name: _metrics(tuple(value)) for name, value in counts.items()},
    }
    if classifier is not None:
        results["classifier"] = {
            "threshold": trained_config.classifier_threshold,
            "training": classifier.training,
        }
    if save_artifacts:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "detections.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image", "method", "x1", "y1", "x2", "y2"])
            writer.writeheader()
            writer.writerows(rows)
        (output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if save_artifacts and examples:
        columns = 3 if classifier is not None else 2
        figure, axes = plt.subplots(len(examples), columns, figsize=(6 * columns, 4 * len(examples)), squeeze=False)
        for index, (image_name, image, ground_truth, method, baseline, trained) in enumerate(examples):
            panels = [(f"Positive-only baseline: {image_name}", baseline), ("Dual-polarity MSER method", method)]
            if classifier is not None:
                panels.append(("Dual-polarity with trained classifier", trained))
            for axis, (title, predictions) in zip(axes[index], panels):
                drawn = image.copy()
                _draw_boxes(drawn, ground_truth, (0, 200, 0))
                _draw_boxes(drawn, predictions, (0, 0, 255))
                axis.imshow(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB))
                axis.set_title(title)
                axis.axis("off")
        figure.tight_layout()
        figure.savefig(output_dir / "qualitative_examples.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MSER text boxes on labelled scene-text images.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--delta", type=int, default=5)
    parser.add_argument("--max-variation", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=0, help="Evaluate first N labelled images; 0 means all")
    parser.add_argument("--model", type=Path, default=None, help="Trained classifier JSON; adds a third result row")
    parser.add_argument("--threshold", type=float, default=None, help="Classifier score cut-off; default is the model's own")
    args = parser.parse_args()

    samples = discover_samples(args.images, args.annotations)
    classifier = CharClassifier.load(args.model) if args.model else None
    results = evaluate_dataset(
        samples,
        DetectionConfig(delta=args.delta, max_variation=args.max_variation),
        args.output,
        limit=args.limit,
        classifier=classifier,
        classifier_threshold=args.threshold,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
