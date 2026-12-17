from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)


@dataclass(frozen=True)
class Sample:
    image_path: Path
    annotation_path: Path | None


_NUMBER = re.compile(r"[\s,]*([-+]?\d+(?:\.\d+)?)(?![\w.])")


def _split_annotation_line(line: str) -> tuple[list[float], str]:
    """Return the leading numbers of a line and the text that follows them.

    The ICDAR files separate the coordinates with commas, with spaces, or with
    both, and the text label comes last, so the numbers are read one by one.
    """
    values: list[float] = []
    position = 0
    while len(values) < 8:
        match = _NUMBER.match(line, position)
        if match is None:
            break
        values.append(float(match.group(1)))
        position = match.end()
    label = line[position:].strip(" \t\r\n,").strip('"')
    return values, label


def parse_annotation_file(path: Path) -> tuple[list[Box], list[Box]]:
    boxes: list[Box] = []
    ignored: list[Box] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            values, label = _split_annotation_line(line)
            if len(values) >= 8:
                xs = values[0:8:2]
                ys = values[1:8:2]
            elif len(values) >= 4:
                xs = values[0:4:2]
                ys = values[1:4:2]
            else:
                continue

            box = Box(
                x1=round(min(xs)),
                y1=round(min(ys)),
                x2=round(max(xs)),
                y2=round(max(ys)),
            )
            if box.width <= 0 or box.height <= 0:
                continue
            if label == "###":
                ignored.append(box)
            else:
                boxes.append(box)
    return boxes, ignored


def _annotation_key(path: Path) -> str:
    key = path.stem.lower()
    if key.startswith("gt_"):
        key = key[3:]
    return key


def discover_samples(images_dir: Path, annotations_dir: Path) -> list[Sample]:
    if not images_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {images_dir}")
    if not annotations_dir.exists():
        raise FileNotFoundError(f"Annotation directory does not exist: {annotations_dir}")

    annotations: dict[str, Path] = {}
    for path in sorted(annotations_dir.rglob("*.txt")):
        annotations.setdefault(_annotation_key(path), path)

    images = sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    return [
        Sample(image_path=image, annotation_path=annotations.get(_annotation_key(image)))
        for image in images
    ]
