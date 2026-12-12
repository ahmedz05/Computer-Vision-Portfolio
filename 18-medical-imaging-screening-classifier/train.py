
import argparse
import json
from collections import Counter
from pathlib import Path

from medical_screening.dataset_manager import (
    scan_dataset,
    create_dataset_summary,
    save_dataset_manifest,
)
from medical_screening.data_pipeline import create_dataloaders
from medical_screening.prediction import create_model
from medical_screening.training_engine import train_model


def main():
    parser = argparse.ArgumentParser(
        description="Train a medical image screening classifier."
    )

    parser.add_argument("--data", required=True)
    parser.add_argument("--architecture", choices=["cnn", "resnet"], default="cnn")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="models/best_model.pt")

    args = parser.parse_args()

    dataset = scan_dataset(args.data)

    summary = create_dataset_summary(dataset)
    print("Dataset summary:")
    print(summary)

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    save_dataset_manifest(
        dataset,
        output_dir / "dataset_manifest.json",
    )

    with (output_dir / "classes.json").open("w", encoding="utf-8") as file:
        json.dump(dataset["classes"], file, indent=2, ensure_ascii=False)

    loaders = create_dataloaders(
        dataset,
        image_size=args.image_size,
        batch_size=args.batch_size,
    )

    class_counts = Counter(
        record.class_index
        for record in dataset["splits"]["train"]
    )

    total = sum(class_counts.values())
    num_classes = len(dataset["classes"])

    weights = [
        total / (num_classes * class_counts[index])
        for index in range(num_classes)
    ]

    model = create_model(
        architecture=args.architecture,
        num_classes=num_classes,
        backbone=args.backbone,
        pretrained=args.pretrained,
    )

    result = train_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        device=args.device,
        class_weights=weights,
        checkpoint_path=args.output,
        class_names=dataset["classes"],
    )

    print("\nTraining finished.")
    print(f"Best epoch: {result['best_epoch']}")
    print(f"Best validation loss: {result['best_val_loss']:.4f}")
    print(f"Checkpoint: {result['checkpoint_path']}")


if __name__ == "__main__":
    main()
