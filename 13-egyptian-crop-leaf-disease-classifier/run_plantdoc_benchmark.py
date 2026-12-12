"""Train and evaluate Project 13 on the public PlantDoc field-image benchmark."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from crop_disease.data_pipeline import create_dataloaders
from crop_disease.evaluation import evaluate_model
from crop_disease.models import build_model
from crop_disease.prediction import load_checkpoint
from crop_disease.training_engine import TrainingConfig, train_model


def run(manifest_path: Path, output_dir: Path, epochs: int = 15,
        batch_size: int = 32, image_size: int = 224,
        device: str = "cpu", seed: int = 42) -> dict:
    torch.set_num_threads(2)
    loaders, class_to_idx = create_dataloaders(
        manifest_path=manifest_path,
        batch_size=batch_size,
        image_size=image_size,
        num_workers=0,
        seed=seed,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_counts = Counter(
        item["label"] for item in manifest["splits"]["train"]
    )
    ordered_labels = [
        label for label, _ in sorted(class_to_idx.items(), key=lambda item: item[1])
    ]
    untrained_classes = [label for label in ordered_labels if train_counts[label] == 0]
    if untrained_classes:
        raise ValueError(
            f"PlantDoc classes have no training examples: {untrained_classes}"
        )
    test_counts = Counter(
        item["label"] for item in manifest["splits"]["test"]
    )
    classes_without_test_support = [
        label for label in ordered_labels if test_counts[label] == 0
    ]
    sample_count = sum(train_counts.values())
    class_weights = torch.tensor(
        [
            sample_count / (len(ordered_labels) * max(train_counts[label], 1))
            for label in ordered_labels
        ],
        dtype=torch.float32,
    )
    class_weights = class_weights / class_weights.mean()
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    model = build_model(num_classes=len(class_to_idx))
    config = TrainingConfig(
        epochs=epochs,
        learning_rate=1e-3,
        patience=5,
        min_delta=1e-4,
    )
    trained = train_model(
        model=model,
        dataloaders=loaders,
        class_to_idx=class_to_idx,
        output_dir=output_dir,
        config=config,
        device=device,
        criterion=criterion,
    )
    model, loaded_mapping = load_checkpoint(
        model=build_model(num_classes=len(class_to_idx)),
        checkpoint_path=trained["checkpoint_path"],
        device=device,
    )
    if loaded_mapping != class_to_idx:
        raise ValueError("Checkpoint class mapping differs from the dataset manifest")

    metrics = evaluate_model(
        model=model,
        test_loader=loaders["test"],
        class_to_idx=class_to_idx,
        device=device,
        output_dir=output_dir,
    )
    report = {
        "dataset": "PlantDoc",
        "task": "28-class field-condition plant disease classification",
        "epochs_completed": len(trained["history"]),
        "best_epoch": trained["best_epoch"],
        "best_validation_loss": trained["best_validation_loss"],
        "class_count": len(class_to_idx),
        "classes_without_test_support": classes_without_test_support,
        "class_weighted_training": True,
        "training_epochs_requested": epochs,
        "train_samples": len(loaders["train"].dataset),
        "validation_samples": len(loaders["validation"].dataset),
        "test_samples": len(loaders["test"].dataset),
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_weighted_f1": metrics["weighted_f1"],
        "per_class_metrics": metrics["per_class_metrics"],
        "confusion_matrix": metrics["confusion_matrix"],
        "limitations": [
            "PlantDoc is not Egypt-specific and does not validate Egyptian crop performance.",
            "This benchmark is not an agricultural diagnosis.",
            "The mirror declares CC BY 4.0, but web-scraped image-level copyright provenance may vary.",
            "The provider test partition is preserved; validation is stratified from provider training data.",
            "One upstream class has only two training images and no provider test images; its test support is zero.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plantdoc_benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/plantdoc"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = run(
        args.manifest, args.output, args.epochs, args.batch_size,
        args.image_size, args.device, args.seed,
    )
    print(json.dumps({
        "test_samples": report["test_samples"],
        "test_accuracy": report["test_accuracy"],
        "test_macro_f1": report["test_macro_f1"],
        "test_weighted_f1": report["test_weighted_f1"],
        "best_epoch": report["best_epoch"],
    }, indent=2))


if __name__ == "__main__":
    main()
