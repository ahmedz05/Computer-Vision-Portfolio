
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from crop_disease.models import LeafCNN
from crop_disease.prediction import (
    load_checkpoint,
    predict_batch,
    save_predictions,
)


SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


def build_model(architecture: str, number_of_classes: int):
    if architecture == "cnn":
        return LeafCNN(num_classes=number_of_classes)

    if architecture == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(
            model.fc.in_features,
            number_of_classes,
        )
        return model

    if architecture == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(
            model.fc.in_features,
            number_of_classes,
        )
        return model

    raise ValueError(f"Unsupported architecture: {architecture}")


def collect_images(input_path: Path):
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError("Unsupported image file extension")

        return [input_path]

    if input_path.is_dir():
        images = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        if not images:
            raise ValueError("No supported images found in the directory")

        return images

    raise FileNotFoundError(f"Input path not found: {input_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Egyptian Crop Leaf-Disease Classifier"
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to best_model.pt",
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Image file or directory containing images",
    )

    parser.add_argument(
        "--architecture",
        choices=["cnn", "resnet18", "resnet50"],
        default="resnet18",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--output",
        default="outputs/predictions.json",
        help="Path for the JSON prediction report",
    )

    args = parser.parse_args()

    try:
        checkpoint_path = Path(args.checkpoint)
        input_path = Path(args.input)

        if args.image_size < 1:
            raise ValueError("image-size must be positive")

        if args.top_k < 1:
            raise ValueError("top-k must be positive")

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        # Read checkpoint metadata before constructing the model.
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint format")

        class_to_idx = checkpoint.get("class_to_idx")

        if not isinstance(class_to_idx, dict):
            raise ValueError("Checkpoint has no valid class mapping")

        model = build_model(
            args.architecture,
            len(class_to_idx),
        )

        model, class_to_idx = load_checkpoint(
            model,
            checkpoint_path,
            device=args.device,
        )

        image_paths = collect_images(input_path)

        predictions = predict_batch(
            model=model,
            image_paths=image_paths,
            class_to_idx=class_to_idx,
            device=args.device,
            image_size=args.image_size,
            top_k=args.top_k,
        )

        output_path = save_predictions(
            predictions,
            args.output,
        )

        print("\nEGYPTIAN CROP LEAF-DISEASE CLASSIFIER")
        print("=" * 48)

        for result in predictions:
            print(f"\nImage: {result['image']}")
            print(f"Prediction: {result['predicted_class']}")
            print(f"Confidence: {result['confidence']:.2%}")

            print("Top predictions:")

            for prediction in result["top_predictions"]:
                print(
                    f"  {prediction['class']}: "
                    f"{prediction['confidence']:.2%}"
                )

        print("\n" + "=" * 48)
        print(f"Images processed: {len(predictions)}")
        print(f"JSON report: {output_path}")
        print("\nNote: Predictions are not confirmed diagnoses.")

    except (ValueError, TypeError, RuntimeError, OSError) as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
