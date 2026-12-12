"""Validate overlapping-image pair annotations for panorama evaluation.

CSV columns: image1,image2,scene_id,split,pair_id. All pairs from one scene stay
in one split. Optional homography_json stores a 3x3 ground-truth matrix.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def prepare(csv_path, root, out):
    rows = []
    seen = set()
    scene_splits = {}
    root = Path(root).resolve()
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image1", "image2", "scene_id", "split", "pair_id"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Required columns: {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            if row["split"] not in {"train", "val", "test"}:
                raise ValueError(f"Invalid split at row {line}")
            pair_id = row["pair_id"].strip()
            scene_id = row["scene_id"].strip()
            if not pair_id or pair_id in seen:
                raise ValueError(f"Empty/duplicate pair_id at row {line}")
            if not scene_id:
                raise ValueError(f"Empty scene_id at row {line}")
            if scene_id in scene_splits and scene_splits[scene_id] != row["split"]:
                raise ValueError(f"Scene leakage across splits: {scene_id}")
            seen.add(pair_id)
            scene_splits[scene_id] = row["split"]
            record = {
                "pair_id": pair_id,
                "scene_id": scene_id,
                "image1": row["image1"],
                "image2": row["image2"],
                "split": row["split"],
            }
            for field in ("image1", "image2"):
                image_path = (root / row[field]).resolve()
                try:
                    image_path.relative_to(root)
                except ValueError as error:
                    raise ValueError(f"{field} escapes dataset root at row {line}") from error
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
            raw_homography = row.get("homography_json", "").strip()
            if raw_homography:
                homography = np.asarray(json.loads(raw_homography), dtype=float)
                if homography.shape != (3, 3) or not np.isfinite(homography).all():
                    raise ValueError(f"Invalid 3x3 homography at row {line}")
                record["homography"] = homography.tolist()
            rows.append(record)
    if not rows:
        raise ValueError("No pairs provided")
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        payload = "".join(
            json.dumps(item) + "\n" for item in rows if item["split"] == split
        )
        (output / f"{split}.jsonl").write_text(payload, encoding="utf-8")
    card = {
        "source": "Source-provided or user-curated overlapping image pairs",
        "pairs": len(rows),
        "scenes": len(scene_splits),
        "split_counts": {
            split: sum(item["split"] == split for item in rows)
            for split in ("train", "val", "test")
        },
        "note": (
            "Landmark retrieval datasets are not automatically panorama-pair "
            "ground truth. Capture or annotate overlapping pairs and homographies separately."
        ),
    }
    (output / "DATASET_CARD.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.annotations, args.root, args.output), indent=2))
