from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.fruits360_classifier import (
    build_prototypes,
    evaluate_prototypes,
    sample_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a reproducible HOG + HSV prototype benchmark on Fruits-360."
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("data/fruits360"),
        help="Directory containing Training/ and Test/ class folders.",
    )
    parser.add_argument("--max-train-per-class", type=int, default=20)
    parser.add_argument("--max-test-per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/fruits360_evaluation.json"),
    )
    args = parser.parse_args()

    train_samples = sample_dataset(
        args.dataset_root / "Training", args.max_train_per_class, args.seed
    )
    test_samples = sample_dataset(
        args.dataset_root / "Test", args.max_test_per_class, args.seed
    )

    labels, prototypes, train_counts = build_prototypes(train_samples)
    metrics = evaluate_prototypes(labels, prototypes, test_samples)

    report = {
        "dataset": "Fruits-360",
        "method": "HOG + HSV colour histogram class prototypes (cosine similarity)",
        "seed": args.seed,
        "max_train_per_class": args.max_train_per_class,
        "max_test_per_class": args.max_test_per_class,
        "training_images_used": int(sum(train_counts.values())),
        "training_classes": len(labels),
        "test_images_sampled": len(test_samples),
        "metrics": metrics,
        "limitations": [
            "This is a lightweight classical-vision baseline, not a deep-learning model.",
            "The benchmark uses a deterministic per-class sample when image limits are set.",
            "Fruits-360 images do not provide physical dimensions or metric calibration.",
            "Classification performance does not validate millimetre measurement accuracy.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "training_images_used": report["training_images_used"],
        "training_classes": report["training_classes"],
        "test_images_sampled": report["test_images_sampled"],
        "evaluated_images": metrics["evaluated_images"],
        "skipped_images": metrics["skipped_images"],
        "accuracy": round(metrics["accuracy"], 6),
        "macro_f1": round(metrics["macro_f1"], 6),
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
