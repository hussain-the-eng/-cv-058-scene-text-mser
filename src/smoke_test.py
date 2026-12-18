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

from .classifier import CharClassifier
from .dataset import discover_samples
from .evaluate import evaluate_dataset
from .features import DetectionConfig
from .synthetic import write_set
from .train_classifier import train_model


def main() -> None:
    config = DetectionConfig()
    with tempfile.TemporaryDirectory(prefix="cv058_smoke_") as temp:
        root = Path(temp)
        write_set(root / "train", 60, seed=1)
        write_set(root / "test", 25, seed=2)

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
