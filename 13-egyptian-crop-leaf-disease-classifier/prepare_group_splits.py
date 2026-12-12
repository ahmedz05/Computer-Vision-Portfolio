"""Create leakage-resistant crop-disease splits from explicit source groups.

Input CSV columns: image_path,label,group_id. A group must represent the
independent source unit (plant, capture session, field, or original image
before augmentation). All rows with the same group_id stay in one split.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "validation", "test")


def create_group_splits(
    annotations_csv: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> dict:
    source = Path(annotations_csv)
    output = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {source}")
    if not (0 < train_ratio < 1 and 0 < validation_ratio < 1
            and train_ratio + validation_ratio < 1):
        raise ValueError("Split ratios must be positive and sum to less than 1")

    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "label", "group_id"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain image_path,label,group_id")
        rows = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            item = {key: (row.get(key) or "").strip() for key in required}
            if not all(item.values()):
                raise ValueError(f"Missing required value on line {line}")
            if item["image_path"] in seen:
                raise ValueError(f"Duplicate image_path on line {line}: {item['image_path']}")
            seen.add(item["image_path"])
            rows.append(item)

    if not rows:
        raise ValueError("Annotation CSV contains no samples")

    by_group = defaultdict(list)
    class_totals = Counter()
    for row in rows:
        by_group[row["group_id"]].append(row)
        class_totals[row["label"]] += 1

    if len(by_group) < 3:
        raise ValueError("At least 3 distinct source groups are required")

    ratios = {
        "train": train_ratio,
        "validation": validation_ratio,
        "test": 1.0 - train_ratio - validation_ratio,
    }
    targets = {
        split: {label: count * ratio for label, count in class_totals.items()}
        for split, ratio in ratios.items()
    }
    total_targets = {split: len(rows) * ratio for split, ratio in ratios.items()}
    current = {split: Counter() for split in SPLITS}
    assigned = {split: [] for split in SPLITS}

    rng = random.Random(seed)
    groups = list(by_group.items())
    rng.shuffle(groups)
    groups.sort(key=lambda item: len(item[1]), reverse=True)

    def cost(split, group_rows):
        projected = current[split] + Counter(row["label"] for row in group_rows)
        label_cost = sum(
            ((projected[label] - targets[split][label]) /
             max(1.0, targets[split][label])) ** 2
            for label in class_totals
        )
        total = sum(projected.values())
        total_cost = ((total - total_targets[split]) /
                      max(1.0, total_targets[split])) ** 2
        return label_cost + total_cost

    for group_id, group_rows in groups:
        candidates = sorted(SPLITS, key=lambda split: (cost(split, group_rows), SPLITS.index(split)))
        chosen = candidates[0]
        assigned[chosen].extend(group_rows)
        current[chosen].update(row["label"] for row in group_rows)

    all_labels = set(class_totals)
    for split in SPLITS:
        present = {row["label"] for row in assigned[split]}
        missing = sorted(all_labels - present)
        if missing:
            raise ValueError(
                f"{split} split is missing classes {missing}; provide more independent "
                "source groups per class or revise the group annotations."
            )

    group_ids = {
        split: sorted({row["group_id"] for row in assigned[split]})
        for split in SPLITS
    }
    for index, first in enumerate(SPLITS):
        for second in SPLITS[index + 1:]:
            overlap = set(group_ids[first]) & set(group_ids[second])
            if overlap:
                raise RuntimeError(f"Source-group leakage detected: {sorted(overlap)}")

    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_path", "label", "group_id"])
            writer.writeheader()
            writer.writerows(sorted(assigned[split], key=lambda row: row["image_path"]))

    card = {
        "source_annotations": str(source.resolve()),
        "split_unit": "group_id (source plant/capture session/field/original image)",
        "seed": seed,
        "sample_counts": {split: len(assigned[split]) for split in SPLITS},
        "group_counts": {split: len(group_ids[split]) for split in SPLITS},
        "class_counts": {split: dict(Counter(row["label"] for row in assigned[split]))
                         for split in SPLITS},
        "group_ids": group_ids,
        "note": "group_id must be assigned from source provenance, not guessed from labels.",
    }
    (output / "SPLIT_CARD.json").write_text(
        json.dumps(card, indent=2), encoding="utf-8"
    )
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", default="data/group_splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    args = parser.parse_args()
    card = create_group_splits(
        args.annotations, args.output, args.seed,
        args.train_ratio, args.validation_ratio
    )
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
