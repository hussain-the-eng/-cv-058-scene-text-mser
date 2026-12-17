from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from .dataset import discover_samples, parse_annotation_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect ICDAR folders and write a small dataset manifest.")
    parser.add_argument("--images", type=Path, required=True, help="Directory containing scene-text images")
    parser.add_argument("--annotations", type=Path, required=True, help="Directory containing word-box text files")
    parser.add_argument("--output", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--limit", type=int, default=50, help="Inspect this many images; use 0 for all")
    args = parser.parse_args()

    samples = discover_samples(args.images, args.annotations)
    if args.limit > 0:
        samples = samples[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    paired = 0
    valid = 0
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image", "annotation", "width", "height", "words", "ignored_words", "readable"],
        )
        writer.writeheader()
        for sample in samples:
            image = cv2.imread(str(sample.image_path))
            readable = image is not None
            valid += int(readable)
            boxes = []
            ignored = []
            if sample.annotation_path is not None:
                paired += 1
                boxes, ignored = parse_annotation_file(sample.annotation_path)
            writer.writerow(
                {
                    "image": str(sample.image_path),
                    "annotation": str(sample.annotation_path or ""),
                    "width": image.shape[1] if readable else "",
                    "height": image.shape[0] if readable else "",
                    "words": len(boxes),
                    "ignored_words": len(ignored),
                    "readable": readable,
                }
            )

    print(f"Images inspected: {len(samples)}")
    print(f"Readable images: {valid}")
    print(f"Images with matched annotations: {paired}")
    print(f"Manifest: {args.output}")
    if len(samples) == 0:
        raise SystemExit("No supported image files were found.")


if __name__ == "__main__":
    main()
