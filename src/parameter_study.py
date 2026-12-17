from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .dataset import discover_samples
from .evaluate import evaluate_dataset
from .features import DetectionConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the effect of MSER delta and max_variation.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/parameter_study"))
    parser.add_argument("--limit", type=int, default=0, help="Use first N labelled images; 0 means all")
    args = parser.parse_args()

    samples = discover_samples(args.images, args.annotations)
    labelled = [sample for sample in samples if sample.annotation_path is not None]
    if args.limit > 0:
        labelled = labelled[:args.limit]
    if not labelled:
        raise SystemExit("No labelled images found; check the dataset directories.")

    args.output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for delta in (3, 5, 7):
        for max_variation in (0.15, 0.25, 0.4):
            run_dir = args.output / f"delta-{delta}_variation-{max_variation:.2f}"
            results = evaluate_dataset(
                labelled,
                DetectionConfig(delta=delta, max_variation=max_variation),
                run_dir,
                save_artifacts=False,
            )
            method = results["methods"]["dual_polarity_method"]
            rows.append(
                {
                    "delta": delta,
                    "max_variation": max_variation,
                    "images": results["images_with_annotations"],
                    "precision": method["precision"],
                    "recall": method["recall"],
                    "f_measure": method["f_measure"],
                }
            )
            print(f"delta={delta}, max_variation={max_variation:.2f}: F={method['f_measure']:.4f}")

    with (args.output / "parameter_study.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["delta", "max_variation", "images", "precision", "recall", "f_measure"],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
