
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from crop_ocr.dataset import (
    ArabicOCRDataset,
    DEFAULT_ARABIC_CHARACTERS,
    build_vocabulary,
    collate_batch,
    load_annotations,
)
from crop_ocr.training import train_model


def main():
    parser = argparse.ArgumentParser(
        description="Train the Arabic CRNN OCR model."
    )

    parser.add_argument(
        "--data-dir",
        default="assets/dataset",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--image-width", type=int, default=512)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    data_dir = (project_dir / args.data_dir).resolve()

    train_csv = data_dir / "train.csv"
    val_csv = data_dir / "val.csv"

    train_records = load_annotations(train_csv)
    val_records = load_annotations(val_csv)
    test_records = load_annotations(data_dir / "test.csv")

    # Use a fixed language alphabet in addition to characters observed in
    # training labels. This avoids rejecting a valid held-out Arabic digit or
    # punctuation mark that is absent from a small training partition.
    char_to_idx = build_vocabulary(
        (record["text"] for record in train_records),
        extra_characters=DEFAULT_ARABIC_CHARACTERS,
    )

    for split_name, records in (("validation", val_records), ("test", test_records)):
        for record in records:
            unknown = set(record["text"]) - set(char_to_idx)
            if unknown:
                raise ValueError(
                    f"{split_name.title()} set contains characters outside the declared OCR alphabet: {unknown}"
                )

    train_dataset = ArabicOCRDataset(
        train_csv,
        data_dir,
        char_to_idx,
        image_height=args.image_height,
        image_width=args.image_width,
    )

    val_dataset = ArabicOCRDataset(
        val_csv,
        data_dir,
        char_to_idx,
        image_height=args.image_height,
        image_width=args.image_width,
    )

    generator = torch.Generator().manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_batch,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )

    output_dir = project_dir / "outputs"

    result = train_model(
        train_loader=train_loader,
        val_loader=val_loader,
        char_to_idx=char_to_idx,
        output_dir=output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        device=args.device,
    )

    print("\nTraining finished.")
    print(f"Best epoch: {result['best_epoch']}")
    print(f"Best validation loss: {result['best_validation_loss']:.4f}")
    print(f"Checkpoint: {result['checkpoint_path']}")


if __name__ == "__main__":
    main()
