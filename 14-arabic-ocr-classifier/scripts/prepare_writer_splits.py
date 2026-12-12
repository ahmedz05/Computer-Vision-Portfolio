"""Create writer-independent train/validation/test CSVs for Arabic OCR.

Input CSV columns: image_path,text,writer_id
The script keeps all samples from a writer in exactly one split. It does not
download KHATT or infer writer identity; the source annotations must supply it.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def create_writer_splits(
    annotations_csv: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict:
    source = Path(annotations_csv)
    output = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {source}")
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")

    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "text", "writer_id"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Input CSV must contain image_path,text,writer_id")
        records = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            image_path = (row.get("image_path") or "").strip()
            text = row.get("text")
            writer_id = (row.get("writer_id") or "").strip()
            if not image_path or not writer_id or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing image_path, text, or writer_id on line {line}")
            key = (image_path, writer_id)
            if key in seen:
                raise ValueError(f"Duplicate image/writer record on line {line}: {key}")
            seen.add(key)
            records.append({
                "image_path": image_path,
                "text": text,
                "writer_id": writer_id,
            })

    if not records:
        raise ValueError("Input annotation file contains no samples.")

    by_writer = defaultdict(list)
    for record in records:
        by_writer[record["writer_id"]].append(record)

    writers = sorted(by_writer)
    if len(writers) < 3:
        raise ValueError("At least 3 distinct writers are required for three splits.")

    random.Random(seed).shuffle(writers)
    n = len(writers)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1

    assignments = {}
    for writer in writers[:n_train]:
        assignments[writer] = "train"
    for writer in writers[n_train:n_train + n_val]:
        assignments[writer] = "val"
    for writer in writers[n_train + n_val:]:
        assignments[writer] = "test"

    splits = {name: [] for name in ("train", "val", "test")}
    for writer, writer_records in by_writer.items():
        splits[assignments[writer]].extend(writer_records)

    output.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_path", "text", "writer_id"])
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: row["image_path"]))

    card = {
        "source_annotations": str(source.resolve()),
        "split_unit": "writer_id",
        "seed": seed,
        "writer_counts": {split: len({r["writer_id"] for r in rows}) for split, rows in splits.items()},
        "sample_counts": {split: len(rows) for split, rows in splits.items()},
        "writer_ids": {split: sorted({r["writer_id"] for r in rows}) for split, rows in splits.items()},
        "note": "Writer IDs are taken from source annotations; this script does not infer or verify identity.",
    }
    import json
    (output / "SPLIT_CARD.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", default="data/writer_splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(create_writer_splits(args.annotations, args.output, args.seed))


if __name__ == "__main__":
    main()
