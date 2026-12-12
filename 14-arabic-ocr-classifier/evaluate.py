
import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from crop_ocr.dataset import ArabicOCRDataset, collate_batch
from crop_ocr.evaluation import evaluate_model
from crop_ocr.recognition import load_recognizer


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the Arabic CRNN OCR model on a labeled test dataset."
    )
    parser.add_argument("--data-dir", default="assets/dataset")
    parser.add_argument("--checkpoint", default="outputs/best_model.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument("--output", default="outputs/evaluation.json")
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    project_dir = Path(__file__).resolve().parent
    data_dir = (project_dir / args.data_dir).resolve()
    checkpoint_path = (project_dir / args.checkpoint).resolve()
    output_path = (project_dir / args.output).resolve()

    test_csv = data_dir / "test.csv"

    if not test_csv.is_file():
        raise FileNotFoundError(
            f"Test annotations not found: {test_csv}"
        )

    recognizer = load_recognizer(
        checkpoint_path,
        device=args.device,
    )

    test_dataset = ArabicOCRDataset(
        csv_path=test_csv,
        image_root=data_dir,
        char_to_idx=recognizer["char_to_idx"],
        image_height=recognizer["image_height"],
        image_width=recognizer["image_width"],
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )

    metrics = evaluate_model(
        model=recognizer["model"],
        loader=test_loader,
        idx_to_char=recognizer["idx_to_char"],
        device=recognizer["device"],
    )

    metrics["checkpoint"] = str(checkpoint_path)
    metrics["device"] = str(recognizer["device"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nArabic OCR Evaluation")
    print("---------------------")
    print(f"Samples:              {metrics['samples']}")
    print(f"Character Error Rate: {metrics['character_error_rate']:.4f}")
    print(f"Word Error Rate:      {metrics['word_error_rate']:.4f}")
    print(f"Exact Match Accuracy: {metrics['exact_match_accuracy']:.4f}")
    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()
