"""Prepare official CULane split manifests from its list files and .lines.txt labels.

Expected layout: ROOT/list/{train,val,test}.txt and images under ROOT/driver_*.
Each image has an adjacent .lines.txt file containing whitespace-separated
x y coordinate pairs, one lane per line. Official split membership is kept.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SPLITS = ("train", "val", "test")


def _parse_lane_file(path: Path) -> list[list[list[float]]]:
    lanes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        tokens = line.split()
        if not tokens:
            continue
        if len(tokens) < 4 or len(tokens) % 2:
            raise ValueError(f"Malformed lane coordinates in {path}:{line_number}")
        try:
            values = [float(token) for token in tokens]
        except ValueError as exc:
            raise ValueError(f"Non-numeric lane coordinate in {path}:{line_number}") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite lane coordinate in {path}:{line_number}")
        lanes.append([[values[i], values[i + 1]] for i in range(0, len(values), 2)])
    return lanes


def prepare_manifests(dataset_root: str | Path, output_dir: str | Path) -> dict:
    root = Path(dataset_root).expanduser().resolve()
    lists = root / "list"
    output = Path(output_dir)
    if not lists.is_dir():
        raise FileNotFoundError(f"CULane list directory not found: {lists}")

    manifests = {}
    seen = set()
    for split in SPLITS:
        list_path = lists / f"{split}.txt"
        if not list_path.is_file():
            raise FileNotFoundError(f"Missing official split list: {list_path}")
        records = []
        for line_number, raw in enumerate(list_path.read_text(encoding="utf-8").splitlines(), 1):
            image_rel = raw.strip().split()[0] if raw.strip() else ""
            if not image_rel:
                continue
            normalized = image_rel.lstrip("/\\")
            image_path = (root / normalized).resolve()
            try:
                image_path.relative_to(root)
            except ValueError as exc:
                raise ValueError(
                    f"Image path escapes the dataset root in {list_path}:{line_number}: {image_rel}"
                ) from exc
            annotation_path = image_path.with_suffix(".lines.txt")
            if not image_path.is_file():
                raise FileNotFoundError(f"Image listed in {list_path}:{line_number} not found: {image_path}")
            if not annotation_path.is_file():
                raise FileNotFoundError(f"Lane annotation not found: {annotation_path}")
            key = image_path.resolve()
            if key in seen:
                raise ValueError(f"Image appears in more than one official split: {image_rel}")
            seen.add(key)
            lanes = _parse_lane_file(annotation_path)
            sequence_id = image_path.parent.name
            records.append({
                "image": image_path.relative_to(root).as_posix(),
                "annotation": annotation_path.relative_to(root).as_posix(),
                "sequence_id": sequence_id,
                "split": split,
                "lanes": lanes,
                "lane_count": len(lanes),
            })
        if not records:
            raise ValueError(f"Official {split} list contains no samples")
        manifests[split] = records

    output.mkdir(parents=True, exist_ok=True)
    for split, records in manifests.items():
        target = output / f"{split}.jsonl"
        target.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    card = {
        "dataset": "CULane",
        "dataset_root": str(root),
        "split_source": "official list/{train,val,test}.txt",
        "annotation_format": "adjacent .lines.txt; one lane per line; x y coordinate pairs",
        "sample_counts": {split: len(records) for split, records in manifests.items()},
        "sequence_counts": {
            split: len({record["sequence_id"] for record in records})
            for split, records in manifests.items()
        },
        "limitations": [
            "This prepares annotations; it does not run lane detection or calculate benchmark lane F1.",
            "CULane annotates selected lane markings, not every road marking.",
            "Benchmark compatibility requires the official evaluator and its exact matching settings.",
            "The dataset does not establish Cairo road-scene generalization.",
        ],
    }
    (output / "DATASET_CARD.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", default="data/culane_manifests")
    args = parser.parse_args()
    print(json.dumps(prepare_manifests(args.dataset_root, args.output), indent=2))


if __name__ == "__main__":
    main()
