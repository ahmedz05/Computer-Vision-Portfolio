"""Normalize point annotations into image-level crowd-counting manifests.

Input CSV columns: image_path,width,height,split,point_x,point_y. Use one row
per head point; include one row with blank point_x/point_y for zero-count
images. Preserve the dataset's official split field.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")


def prepare_point_manifests(annotations_csv: str | Path, output_dir: str | Path) -> dict:
    source = Path(annotations_csv)
    output = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {source}")

    images = {}
    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "width", "height", "split", "point_x", "point_y"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain image_path,width,height,split,point_x,point_y")
        for line, row in enumerate(reader, start=2):
            image_path = (row.get("image_path") or "").strip()
            split = (row.get("split") or "").strip().lower()
            if not image_path or split not in SPLITS:
                raise ValueError(f"Invalid image_path or split on line {line}")
            try:
                width, height = int(row["width"]), int(row["height"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid image dimensions on line {line}") from exc
            if width <= 0 or height <= 0:
                raise ValueError(f"Image dimensions must be positive on line {line}")

            if image_path not in images:
                images[image_path] = {
                    "image": image_path, "width": width, "height": height,
                    "split": split, "points": [],
                }
            record = images[image_path]
            if (record["width"], record["height"], record["split"]) != (width, height, split):
                raise ValueError(f"Inconsistent metadata for {image_path}")

            x_text = (row.get("point_x") or "").strip()
            y_text = (row.get("point_y") or "").strip()
            if bool(x_text) != bool(y_text):
                raise ValueError(f"Both point_x and point_y must be present on line {line}")
            if x_text:
                try:
                    x, y = float(x_text), float(y_text)
                except ValueError as exc:
                    raise ValueError(f"Invalid point coordinates on line {line}") from exc
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError(f"Non-finite point coordinates on line {line}")
                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"Point outside image bounds on line {line}")
                record["points"].append([x, y])

    if not images:
        raise ValueError("Annotation CSV contains no image records")

    manifests = {split: [] for split in SPLITS}
    for record in images.values():
        manifests[record["split"]].append(record)
    if any(not manifests[split] for split in SPLITS):
        raise ValueError("All official train, val, and test splits must contain images")

    output.mkdir(parents=True, exist_ok=True)
    for split, records in manifests.items():
        records.sort(key=lambda record: record["image"])
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(record) + "\\n" for record in records),
            encoding="utf-8",
        )

    card = {
        "dataset": "JHU-CROWD++ (normalized annotation CSV)",
        "source_annotations": str(source.resolve()),
        "annotation_semantics": "head-center point coordinates",
        "split_policy": "official split column; no image-level reshuffling",
        "image_counts": {split: len(records) for split, records in manifests.items()},
        "head_counts": {
            split: sum(len(record["points"]) for record in records)
            for split, records in manifests.items()
        },
        "zero_point_images": {
            split: sum(not record["points"] for record in records)
            for split, records in manifests.items()
        },
        "limitations": [
            "This is a normalized CSV adapter, not a parser for every provider archive format.",
            "It does not generate density maps or run the estimator.",
            "Verify provider terms before downloading or using the dataset.",
            "Academic/non-commercial terms apply to JHU-CROWD++; check the current agreement.",
            "Benchmark results do not establish Hajj/Umrah operational safety.",
        ],
    }
    (output / "DATASET_CARD.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", default="data/crowd_manifests")
    args = parser.parse_args()
    print(json.dumps(prepare_point_manifests(args.annotations, args.output), indent=2))


if __name__ == "__main__":
    main()
