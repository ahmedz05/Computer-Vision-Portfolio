"""Create leakage-safe manifests by splitting complete source videos.

Expected layout:
    dataset/
      real/
        source_video_001/frame_000001.jpg
        source_video_001/frame_000002.jpg
        source_video_002/frame_000001.jpg
      fake/
        source_video_101/frame_000001.jpg

Each immediate subdirectory under real/ or fake/ must contain frames from
exactly one source video. The whole directory is assigned to one split.
Flat class directories are rejected because frame-level random splitting
would leak near-duplicate frames across train/validation/test.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def _allocate_video_splits(video_ids: list[str], seed: int,
                           train_ratio: float, val_ratio: float) -> dict[str, str]:
    if len(video_ids) < 3:
        raise ValueError(
            "Each class needs at least 3 distinct source-video folders "
            "for train/val/test splitting."
        )
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")

    shuffled = sorted(video_ids)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1

    assignments = {}
    for video_id in shuffled[:n_train]:
        assignments[video_id] = "train"
    for video_id in shuffled[n_train:n_train + n_val]:
        assignments[video_id] = "val"
    for video_id in shuffled[n_train + n_val:]:
        assignments[video_id] = "test"
    return assignments


def create_splits(dataset_dir: Path, output_dir: Path, seed: int = 42,
                  train_ratio: float = 0.7, val_ratio: float = 0.15):
    dataset_dir = Path(dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()
    all_rows = []
    split_video_ids = {name: set() for name in SPLITS}
    counts = Counter()

    for label in ("real", "fake"):
        class_dir = dataset_dir / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory: {class_dir}")

        video_dirs = sorted(path for path in class_dir.iterdir() if path.is_dir())
        flat_images = [path for path in class_dir.iterdir()
                       if path.is_file() and path.suffix.lower() in EXTENSIONS]
        if flat_images:
            raise ValueError(
                f"Found images directly under {class_dir}. Put each video's "
                "frames in its own subdirectory; frame-level splitting is unsafe."
            )

        video_dirs = [
            (video_dir, sorted(
                path for path in video_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in EXTENSIONS
            ))
            for video_dir in video_dirs
        ]
        video_dirs = [(folder, images) for folder, images in video_dirs if images]
        if len(video_dirs) < 3:
            raise ValueError(
                f"At least 3 source-video folders with images are required in {class_dir}"
            )

        assignments = _allocate_video_splits(
            [folder.name for folder, _ in video_dirs],
            seed=seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )

        for folder, images in video_dirs:
            split = assignments[folder.name]
            split_video_ids[split].add(f"{label}/{folder.name}")
            for image_path in images:
                all_rows.append({
                    "image_path": str(image_path.resolve()),
                    "label": label,
                    "source_video_id": f"{label}/{folder.name}",
                    "split": split,
                })
                counts[split] += 1

    if not all_rows:
        raise ValueError("No frame images found.")

    # Ensure no source video can occur in more than one split.
    if (split_video_ids["train"] & split_video_ids["val"] or
            split_video_ids["train"] & split_video_ids["test"] or
            split_video_ids["val"] & split_video_ids["test"]):
        raise RuntimeError("Source-video leakage detected between splits.")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        rows = [row for row in all_rows if row["split"] == split]
        with (output_dir / f"{split}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["image_path", "label", "source_video_id"],
            )
            writer.writeheader()
            writer.writerows(rows)

    card = {
        "dataset_root": str(dataset_dir),
        "split_unit": "complete source video (directory)",
        "seed": seed,
        "image_counts": dict(counts),
        "video_counts": {split: len(ids) for split, ids in split_video_ids.items()},
        "source_video_ids": {split: sorted(ids) for split, ids in split_video_ids.items()},
        "limitations": [
            "The folder name is treated as the source-video identifier.",
            "Frames must be extracted into one directory per original source video.",
            "This script does not verify dataset licensing or authenticity labels.",
        ],
    }
    (output_dir / "DATASET_SPLIT_CARD.json").write_text(
        __import__("json").dumps(card, indent=2),
        encoding="utf-8",
    )
    return {"image_counts": dict(counts),
            "video_counts": {split: len(ids) for split, ids in split_video_ids.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Folder containing real/ and fake/")
    parser.add_argument("--output", default="data/manifests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()
    print(create_splits(
        Path(args.dataset), Path(args.output), args.seed,
        args.train_ratio, args.val_ratio,
    ))


if __name__ == "__main__":
    main()
