"""Generated sign images with known word boxes.

The smoke test and the example set both use this. The text is drawn with
OpenCV, so the labels are exact. These pictures are made up. They are not ICDAR
and never count as results.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WORDS = ["OPEN", "SHOP", "CAFE", "TAXI", "SALE", "HOTEL", "PIZZA", "BAKERY", "MARKET", "EXIT", "BOOKS", "PARK", "FOOD", "STORE"]
FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
]


def make_sign(rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[int, int, int, int, str]]]:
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


def write_set(folder: Path, count: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    (folder / "images").mkdir(parents=True)
    (folder / "gt").mkdir(parents=True)
    for index in range(1, count + 1):
        image, words = make_sign(rng)
        cv2.imwrite(str(folder / "images" / f"sign_{index}.png"), image)
        lines = [f'{x1} {y1} {x2} {y2} "{text}"' for x1, y1, x2, y2, text in words]
        (folder / "gt" / f"gt_sign_{index}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
