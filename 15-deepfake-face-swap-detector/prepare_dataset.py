"""Create leakage-safe manifests by splitting complete source videos.

Expected layout:
    dataset/
      real/
        source_video_001/frame_000001.jpg
      fake/
        source_video_001/frame_000001.jpg

The same source_video_id directory name must be used in real/ and fake/
when they derive from the same original video. Such groups are assigned once
across all labels, preventing original/manipulated versions from crossing
splits. If provider IDs differ, normalize them to the same source ID before
running this script. Flat class directories are rejected.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def _allocate_video_splits(video_ids: list[str], seed: int,
                           train_ratio: float, val_ratio: float) -> dict[str, str]:
    if len(video_ids) < 3:
        raise ValueError("At least 3 distinct source-video IDs are required for train/val/test.")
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
    grouped = defaultdict(lambda: {"real": [], "fake": []})

    for label in ("real", "fake"):
        class_dir = dataset_dir / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory: {class_dir}")
        flat_images = [p for p in class_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in EXTENSIONS]
        if flat_images:
            raise ValueError(
                f"Found images directly under {class_dir}. Put each video's "
                "frames in its own subdirectory; frame-level splitting is unsafe."
            )
        for video_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            images = sorted(
                p for p in video_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in EXTENSIONS
            )
            if images:
                # A shared source-video ID merges real and manipulated material
                # from the same original video into one indivisible group.
                grouped[video_dir.name][label].extend(images)

    if not grouped:
        raise ValueError("No frame images found.")
    for label in ("real", "fake"):
        group_count = sum(bool(group[label]) for group in grouped.values())
        if group_count < 3:
            raise ValueError(
                f"at least 3 source-video folders (distinct IDs) with {label} frames are required."
            )

    assignments = _allocate_video_splits(
        list(grouped), seed, train_ratio, val_ratio
    )
    rows_by_split = {split: [] for split in SPLITS}
    split_video_ids = {split: set() for split in SPLITS}
    image_counts = Counter()

    for video_id, label_groups in grouped.items():
        split = assignments[video_id]
        split_video_ids[split].add(video_id)
        for label, images in label_groups.items():
            for image_path in images:
                rows_by_split[split].append({
                    "image_path": str(image_path.resolve()),
                    "label": label,
                    "source_video_id": video_id,
                })
                image_counts[split] += 1

    # Every split must contain both classes for meaningful binary evaluation.
    for split, rows in rows_by_split.items():
        labels_present = {row["label"] for row in rows}
        if labels_present != {"real", "fake"}:
            raise ValueError(
                f"{split} split contains labels {sorted(labels_present)}; "
                "each split needs real and fake samples. Normalize matching "
                "original-video IDs across real/fake folders and provide more source videos."
            )

    # A source ID can only be assigned once, regardless of its labels.
    split_sets = [split_video_ids[name] for name in SPLITS]
    if any(split_sets[i] & split_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Source-video leakage detected between splits.")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        with (output_dir / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_path", "label", "source_video_id"])
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: (row["source_video_id"], row["label"], row["image_path"])))

    card = {
        "dataset_root": str(dataset_dir),
        "split_unit": "source video ID shared across real/fake labels",
        "seed": seed,
        "image_counts": dict(image_counts),
        "video_counts": {split: len(ids) for split, ids in split_video_ids.items()},
        "source_video_ids": {split: sorted(ids) for split, ids in split_video_ids.items()},
        "limitations": [
            "Directory names are treated as source-video IDs.",
            "The same original video must use the same ID under real/ and fake/.",
            "Normalize provider source-video IDs before preparation when filenames differ.",
            "This script does not verify dataset licensing or authenticity labels.",
        ],
    }
    (output_dir / "DATASET_SPLIT_CARD.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return {"image_counts": dict(image_counts),
            "video_counts": {split: len(ids) for split, ids in split_video_ids.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Folder containing real/ and fake/")
    parser.add_argument("--output", default="data/manifests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()
    print(create_splits(Path(args.dataset), Path(args.output), args.seed,
                        args.train_ratio, args.val_ratio))


if __name__ == "__main__":
    main()
