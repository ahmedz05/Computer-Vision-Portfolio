"""Create train/val/test CSV manifests from a class-folder dataset.

Expected source layout: dataset/real/*.jpg and dataset/fake/*.jpg.
Split is performed at image level. For video datasets, split by source video
before extracting frames to prevent near-duplicate leakage across splits.
"""
import argparse
import csv
import random
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def create_splits(dataset_dir: Path, output_dir: Path, seed: int = 42,
                  train_ratio: float = 0.7, val_ratio: float = 0.15):
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for label in ("real", "fake"):
        class_dir = dataset_dir / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory: {class_dir}")
        images = sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in EXTENSIONS)
        if len(images) < 3:
            raise ValueError(f"At least 3 images are required in {class_dir}")
        rng.shuffle(images)
        train_end = int(len(images) * train_ratio)
        val_end = train_end + int(len(images) * val_ratio)
        if train_end == 0 or val_end <= train_end or val_end >= len(images):
            raise ValueError(f"Not enough images to split class {label}")
        for split_name, subset in (("train", images[:train_end]),
                                   ("val", images[train_end:val_end]),
                                   ("test", images[val_end:])):
            splits[split_name].extend({"image_path": str(p.resolve()), "label": label} for p in subset)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        rng.shuffle(rows)
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_path", "label"])
            writer.writeheader()
            writer.writerows(rows)
    return {name: len(rows) for name, rows in splits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Folder containing real/ and fake/")
    parser.add_argument("--output", default="data/manifests")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(create_splits(Path(args.dataset), Path(args.output), args.seed))
