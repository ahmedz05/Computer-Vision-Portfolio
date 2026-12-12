import argparse
import json
from pathlib import Path

from medical_screening.dataset_manager import IMAGE_EXTENSIONS
from medical_screening.prediction import (
    load_model,
    predict_image,
    predict_batch,
)


def main():
    parser = argparse.ArgumentParser(
        description="Predict image classes using a trained screening model."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", default="models/best_model.pt")
    parser.add_argument("--classes", required=True)
    parser.add_argument("--architecture", choices=["cnn", "resnet"], default="cnn")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="outputs/predictions.json")

    args = parser.parse_args()

    classes_path = Path(args.classes)

    if not classes_path.is_file():
        raise FileNotFoundError(f"Class list not found: {classes_path}")

    with classes_path.open("r", encoding="utf-8") as file:
        class_names = json.load(file)

    if not isinstance(class_names, list) or not all(
        isinstance(name, str) and name for name in class_names
    ):
        raise ValueError("Class file must contain a JSON list of class names.")

    model, device = load_model(
        checkpoint_path=args.checkpoint,
        class_names=class_names,
        architecture=args.architecture,
        backbone=args.backbone,
        device=args.device,
    )

    input_path = Path(args.input)

    if input_path.is_file():
        results = [
            predict_image(
                model,
                input_path,
                class_names,
                device,
                args.image_size,
            )
        ]
    elif input_path.is_dir():
        image_paths = sorted(
            path for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not image_paths:
            raise ValueError("No supported images found in input directory.")

        results = predict_batch(
            model,
            image_paths,
            class_names,
            device,
            args.image_size,
        )
    else:
        raise FileNotFoundError(f"Input not found: {input_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    for result in results:
        print(
            f"{Path(result['image_path']).name}: "
            f"{result['predicted_class']} "
            f"({result['confidence']:.2%})"
        )

    print(f"\nSaved predictions to: {output_path}")


if __name__ == "__main__":
    main()