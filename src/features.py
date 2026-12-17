from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .dataset import Box


@dataclass(frozen=True)
class DetectionConfig:
    delta: int = 5
    max_variation: float = 0.25
    min_area: int = 60
    max_area: int = 14400
    min_height: int = 8
    max_height_fraction: float = 0.5
    min_aspect: float = 0.08
    max_aspect: float = 1.2
    min_solidity: float = 0.15
    min_stroke_height_ratio: float = 0.025
    max_stroke_height_ratio: float = 0.8
    max_gap_height_ratio: float = 1.8
    min_group_size: int = 2
    # A trained model (src/classifier.py). When set, it replaces the aspect,
    # solidity and stroke filters above. Area and height limits still apply.
    classifier: object | None = field(default=None, compare=False, repr=False)
    classifier_threshold: float = 0.5


@dataclass(frozen=True)
class CharacterCandidate:
    box: Box
    solidity: float
    stroke_width: float
    polarity: str
    extent: float = 0.0
    stroke_variation: float = 0.0
    holes: int = 0
    perimeter_ratio: float = 0.0
    score: float = 0.0


def intersection_over_union(first: Box, second: Box) -> float:
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / union if union > 0 else 0.0


def _measure_region(
    points: np.ndarray,
    image_shape: tuple[int, ...],
    polarity: str,
    extra: bool = False,
) -> CharacterCandidate | None:
    coordinates = np.asarray(points).reshape(-1, 2).astype(np.int32)
    if coordinates.size == 0:
        return None
    x, y, width, height = cv2.boundingRect(coordinates)
    if width <= 0 or height <= 0:
        return None
    image_height, image_width = image_shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image_width, x + width)
    y2 = min(image_height, y + height)
    if x2 <= x1 or y2 <= y1:
        return None

    local_points = coordinates - np.array([x1, y1], dtype=np.int32)
    local_points[:, 0] = np.clip(local_points[:, 0], 0, x2 - x1 - 1)
    local_points[:, 1] = np.clip(local_points[:, 1], 0, y2 - y1 - 1)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    mask[local_points[:, 1], local_points[:, 0]] = 255
    pixel_area = int(cv2.countNonZero(mask))
    if pixel_area == 0:
        return None

    hull = cv2.convexHull(local_points.reshape(-1, 1, 2))
    hull_area = float(cv2.contourArea(hull))
    solidity = min(1.0, pixel_area / max(pixel_area, hull_area))
    # A zero border makes the area outside the box count as background. Without
    # it a region that fills its whole box (the letter I, a bar) has no zero
    # pixel to measure from and gets a meaningless distance.
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    inside = distance[mask > 0]
    stroke_width = float(2.0 * np.median(inside)) if inside.size else 0.0
    box = Box(x1=x1, y1=y1, x2=x2, y2=y2)
    if not extra:
        return CharacterCandidate(box=box, solidity=solidity, stroke_width=stroke_width, polarity=polarity)

    # Extra numbers for the classifier.
    extent = pixel_area / float(mask.shape[0] * mask.shape[1])
    ridge = inside[distance[mask > 0] >= cv2.dilate(distance, np.ones((3, 3), np.uint8))[mask > 0] - 1e-6]
    stroke_variation = float(ridge.std() / ridge.mean()) if ridge.size and ridge.mean() > 0 else 0.0
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    outline = 0.0
    if hierarchy is not None:
        for contour, relation in zip(contours, hierarchy[0]):
            if relation[3] == -1:
                outline += cv2.arcLength(contour, True)
            else:
                holes += 1
    perimeter_ratio = outline / (2.0 * (mask.shape[0] + mask.shape[1]))
    return CharacterCandidate(
        box=box,
        solidity=solidity,
        stroke_width=stroke_width,
        polarity=polarity,
        extent=extent,
        stroke_variation=stroke_variation,
        holes=min(holes, 4),
        perimeter_ratio=perimeter_ratio,
    )


def passes_hand_filters(candidate: CharacterCandidate, config: DetectionConfig) -> bool:
    """The settings-based rules for what a character looks like (aspect, solidity, stroke)."""
    box = candidate.box
    aspect = box.width / box.height
    if aspect < config.min_aspect or aspect > config.max_aspect:
        return False
    if candidate.solidity < config.min_solidity:
        return False
    stroke_ratio = candidate.stroke_width / box.height
    return config.min_stroke_height_ratio <= stroke_ratio <= config.max_stroke_height_ratio


def _collect_regions(
    gray: np.ndarray,
    polarity: str,
    config: DetectionConfig,
    hand_filters: bool = True,
) -> list[CharacterCandidate]:
    detector = cv2.MSER_create(
        int(config.delta),
        int(config.min_area),
        int(config.max_area),
        float(config.max_variation),
    )
    # By default one call finds light and dark regions together. Run only the
    # second pass so each image gives one polarity (light-on-dark).
    detector.setPass2Only(True)
    source = gray if polarity == "positive" else cv2.bitwise_not(gray)
    regions, _ = detector.detectRegions(source)
    candidates: list[CharacterCandidate] = []
    image_height, _ = gray.shape[:2]
    maximum_height = max(config.min_height, round(image_height * config.max_height_fraction))

    model = config.classifier if hand_filters else None
    extra = model is not None or not hand_filters

    for region in regions:
        candidate = _measure_region(region, gray.shape, polarity, extra=extra)
        if candidate is None:
            continue
        box = candidate.box
        if box.height < config.min_height or box.height > maximum_height:
            continue
        if hand_filters and model is None and not passes_hand_filters(candidate, config):
            continue
        candidates.append(candidate)

    if model is not None and candidates:
        from .classifier import feature_vector

        scores = model.score(np.array([feature_vector(item, image_height) for item in candidates]))
        candidates = [
            replace(item, score=float(score))
            for item, score in zip(candidates, scores)
            if score >= config.classifier_threshold
        ]
    return candidates


def _deduplicate(candidates: list[CharacterCandidate], threshold: float = 0.9) -> list[CharacterCandidate]:
    ranked = sorted(candidates, key=lambda item: (item.score, item.solidity), reverse=True)
    kept: list[CharacterCandidate] = []
    for candidate in ranked:
        if all(intersection_over_union(candidate.box, existing.box) < threshold for existing in kept):
            kept.append(candidate)
    return kept


def detect_character_candidates(
    image: np.ndarray,
    config: DetectionConfig,
    both_polarities: bool = True,
) -> list[CharacterCandidate]:
    if image is None or image.size == 0:
        raise ValueError("Cannot run MSER on an empty image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    polarities = ("positive", "negative") if both_polarities else ("positive",)
    candidates = [
        candidate
        for polarity in polarities
        for candidate in _collect_regions(gray, polarity, config)
    ]
    return _deduplicate(candidates)


def collect_training_regions(image: np.ndarray, config: DetectionConfig) -> list[CharacterCandidate]:
    """MSER regions with only the size limits applied, for building training data."""
    if image is None or image.size == 0:
        raise ValueError("Cannot run MSER on an empty image")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    candidates = [
        candidate
        for polarity in ("positive", "negative")
        for candidate in _collect_regions(gray, polarity, config, hand_filters=False)
    ]
    return _deduplicate(candidates)


def _box_around(boxes: list[Box]) -> Box:
    return Box(
        x1=min(box.x1 for box in boxes),
        y1=min(box.y1 for box in boxes),
        x2=max(box.x2 for box in boxes),
        y2=max(box.y2 for box in boxes),
    )


def _inside(inner: Box, outer: Box) -> bool:
    return (
        inner != outer
        and inner.x1 >= outer.x1
        and inner.y1 >= outer.y1
        and inner.x2 <= outer.x2
        and inner.y2 <= outer.y2
    )


def group_characters(
    candidates: list[CharacterCandidate],
    config: DetectionConfig,
) -> list[tuple[Box, int]]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: (item.box.x1, item.box.y1))
    parents = list(range(len(ordered)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for first_index, first in enumerate(ordered):
        first_box = first.box
        first_height = first_box.height
        for second_index in range(first_index + 1, len(ordered)):
            second = ordered[second_index]
            second_box = second.box
            horizontal_gap = max(0, second_box.x1 - first_box.x2)
            allowed_gap = config.max_gap_height_ratio * max(first_height, second_box.height)
            if horizontal_gap > allowed_gap:
                break
            height_ratio = max(first_height, second_box.height) / max(1, min(first_height, second_box.height))
            if height_ratio > 2.5:
                continue
            vertical_overlap = max(0, min(first_box.y2, second_box.y2) - max(first_box.y1, second_box.y1))
            overlap_ratio = vertical_overlap / max(1, min(first_height, second_box.height))
            center_delta = abs((first_box.y1 + first_box.y2) / 2 - (second_box.y1 + second_box.y2) / 2)
            if overlap_ratio < 0.35 and center_delta > 0.35 * max(first_height, second_box.height):
                continue
            if first.stroke_width > 0 and second.stroke_width > 0:
                stroke_ratio = max(first.stroke_width, second.stroke_width) / min(first.stroke_width, second.stroke_width)
                if stroke_ratio > 3.0:
                    continue
            union(first_index, second_index)

    groups: dict[int, list[Box]] = {}
    for index, candidate in enumerate(ordered):
        groups.setdefault(find(index), []).append(candidate.box)

    kept = [boxes for boxes in groups.values() if len(boxes) >= config.min_group_size]
    words: list[tuple[Box, int]] = []
    for boxes in kept:
        word = _box_around(boxes)
        # A box inside one letter of another word is a hole, as in "A" or "4".
        if any(_inside(word, letter) for other in kept if other is not boxes for letter in other):
            continue
        words.append((word, len(boxes)))
    return sorted(words, key=lambda item: (item[0].y1, item[0].x1))


def detect_words(
    image: np.ndarray,
    config: DetectionConfig,
    both_polarities: bool = True,
) -> list[Box]:
    candidates = detect_character_candidates(image, config, both_polarities=both_polarities)
    return [box for box, _ in group_characters(candidates, config)]
