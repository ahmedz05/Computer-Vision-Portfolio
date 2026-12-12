
import argparse
import json
from pathlib import Path

from crop_ocr.recognition import (
    load_recognizer,
    predict_batch,
)


SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}


def main():
    parser = argparse.ArgumentParser(
        description="Recognize Arabic text from image files."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Image path or directory of images.",
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/best_model.pt",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--output",
        default="outputs/predictions.json",
    )

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = project_dir / input_path

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = project_dir / checkpoint_path

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_dir / output_path

    if input_path.is_file():
        image_paths = [input_path]
    elif input_path.is_dir():
        image_paths = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        raise FileNotFoundError(input_path)

    if not image_paths:
        raise ValueError("No supported images were found.")

    recognizer = load_recognizer(
        checkpoint_path,
        device=args.device,
    )

    results = predict_batch(
        image_paths,
        recognizer,
    )

    for result in results:
        print(f"\nImage: {result['image']}")
        print(f"Recognized text: {result['text']}")
        print(
            "Mean timestep confidence: "
            f"{result['mean_timestep_confidence']:.4f}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
