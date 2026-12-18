from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import time
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

from .classifier import CharClassifier
from .dataset import parse_annotation_file
from .features import DetectionConfig, detect_character_candidates, detect_words, group_characters


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_FILE = PROJECT_ROOT / "dashboard" / "index.html"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_FILE = PROJECT_ROOT / "models" / "char_classifier.json"
EXAMPLES_DIR = PROJECT_ROOT / "examples"
EXAMPLE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,60}$")
MAX_REQUEST_BYTES = 23 * 1024 * 1024  # a 16 MB image grows by a third as base64
MAX_ANALYSIS_SIDE = 1600  # larger photos are shrunk so letters fit the MSER area limits


def _box_data(box) -> list[int]:
    return [box.x1, box.y1, box.x2, box.y2]


def _make_demo_image() -> np.ndarray:
    image = np.full((340, 960, 3), (247, 244, 236), dtype=np.uint8)
    cv2.rectangle(image, (50, 48), (910, 292), (28, 41, 58), -1)
    cv2.putText(image, "OPEN DAILY", (88, 142), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (235, 226, 202), 3, cv2.LINE_AA)
    cv2.putText(image, "SHOP 24/7", (88, 238), cv2.FONT_HERSHEY_SIMPLEX, 2.1, (255, 255, 255), 5, cv2.LINE_AA)
    return image


def _encode_png(image: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode preview image")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


_model_cache: dict[str, object] = {"stamp": None, "model": None, "error": ""}


def _current_model() -> tuple[CharClassifier | None, str]:
    """The trained classifier, if models/char_classifier.json exists. Reloaded when the file changes."""
    try:
        stamp = MODEL_FILE.stat().st_mtime_ns
    except OSError:
        _model_cache.update(stamp=None, model=None, error="")
        return None, ""
    if _model_cache["stamp"] != stamp:
        try:
            _model_cache.update(stamp=stamp, model=CharClassifier.load(MODEL_FILE), error="")
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            _model_cache.update(stamp=stamp, model=None, error=f"Could not read the trained model: {error}")
    return _model_cache["model"], str(_model_cache["error"])


def _example_names() -> list[str]:
    """Names of the generated example pictures, if the examples folder is there."""
    folder = EXAMPLES_DIR / "images"
    if not folder.is_dir():
        return []
    return sorted(path.stem for path in folder.glob("*.jpg") if EXAMPLE_NAME.match(path.stem))


def _example_truth(name: object) -> list[list[int]]:
    if not isinstance(name, str) or not EXAMPLE_NAME.match(name):
        return []
    label_file = EXAMPLES_DIR / "ground_truth" / f"gt_{name}.txt"
    if not label_file.is_file():
        return []
    boxes, _ = parse_annotation_file(label_file)
    return [_box_data(box) for box in boxes]


def _analyze(payload: dict[str, object]) -> dict[str, object]:
    image_data = str(payload.get("image", ""))
    if "," not in image_data:
        raise ValueError("Choose an image or load the built-in sample first")
    _, encoded_text = image_data.split(",", 1)
    image_bytes = base64.b64decode(encoded_text, validate=True)
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The selected file could not be decoded as an image")
    height, width = image.shape[:2]
    scale = min(1.0, MAX_ANALYSIS_SIDE / max(height, width))
    if scale < 1.0:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    config = DetectionConfig(
        delta=max(1, min(20, int(payload.get("delta", 5)))),
        max_variation=max(0.05, min(0.95, float(payload.get("max_variation", 0.25)))),
        max_gap_height_ratio=max(0.5, min(4.0, float(payload.get("max_gap_height_ratio", 1.8)))),
    )
    started = time.perf_counter()
    candidates = detect_character_candidates(image, config, both_polarities=True)
    full_words = [box for box, _ in group_characters(candidates, config)]
    baseline_words = detect_words(image, config, both_polarities=False)
    model, _ = _current_model()
    trained_words = None
    if model is not None:
        trained_words = detect_words(
            image,
            replace(config, classifier=model, classifier_threshold=model.threshold),
            both_polarities=True,
        )
    elapsed_ms = (time.perf_counter() - started) * 1000
    positive_count = sum(candidate.polarity == "positive" for candidate in candidates)
    negative_count = sum(candidate.polarity == "negative" for candidate in candidates)
    visible_candidates = candidates[:1500]

    def original_box(box) -> list[int]:
        return [round(value / scale) for value in _box_data(box)]

    return {
        "width": int(width),
        "height": int(height),
        "elapsed_ms": round(elapsed_ms, 1),
        "positive_regions": positive_count,
        "negative_regions": negative_count,
        "candidate_boxes": [original_box(candidate.box) for candidate in visible_candidates],
        "baseline_boxes": [original_box(box) for box in baseline_words],
        "full_boxes": [original_box(box) for box in full_words],
        "trained_boxes": None if trained_words is None else [original_box(box) for box in trained_words],
        "ground_truth": _example_truth(payload.get("example")),
        "settings": {
            "delta": config.delta,
            "max_variation": config.max_variation,
            "max_gap_height_ratio": config.max_gap_height_ratio,
        },
    }


def _read_saved_results() -> dict[str, object]:
    metrics_path = RESULTS_DIR / "metrics.json"
    metrics = None
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metrics = None

    study_path = RESULTS_DIR / "parameter_study" / "parameter_study.csv"
    study: list[dict[str, str]] = []
    if study_path.exists():
        try:
            with study_path.open("r", encoding="utf-8", newline="") as stream:
                study = list(csv.DictReader(stream))
        except OSError:
            study = []
    model, model_error = _current_model()
    model_info = {"available": model is not None, "error": model_error}
    if model is not None:
        model_info["training"] = model.training
    return {"metrics": metrics, "parameter_study": study, "model": model_info}


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            try:
                data = DASHBOARD_FILE.read_bytes()
            except OSError:
                self.send_error(500, "Dashboard page is missing")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/results":
            self._send_json(200, _read_saved_results())
            return
        if path == "/api/examples":
            self._send_json(200, {"items": _example_names()})
            return
        if path.startswith("/examples/images/") and path.endswith(".jpg"):
            name = path[len("/examples/images/"):-len(".jpg")]
            file = EXAMPLES_DIR / "images" / f"{name}.jpg"
            if EXAMPLE_NAME.match(name) and file.is_file():
                data = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
        self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in ("/api/analyze", "/api/sample"):
            self.send_error(404)
            return
        if path == "/api/sample":
            self._send_json(200, {"image": _encode_png(_make_demo_image()), "synthetic": True})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("Image request is empty or too large (16 MB maximum)")
            payload = json.loads(self.rfile.read(length))
            self._send_json(200, _analyze(payload))
        except (ValueError, TypeError, json.JSONDecodeError, cv2.error) as error:
            self._send_json(400, {"error": str(error)})

    def log_message(self, format: str, *args: object) -> None:
        print("[dashboard] " + format % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the local CV-058 visual dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"CV-058 dashboard: {url}")
    print("Images are processed locally on this computer. Press Ctrl+C to stop the dashboard.")
    if not args.no_browser:
        webbrowser.open(url, new=2)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
