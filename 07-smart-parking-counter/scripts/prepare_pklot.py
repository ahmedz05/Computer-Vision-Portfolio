"""Prepare the original PKLot archive into a leakage-aware JSONL manifest.

Expected archive layout:
    PKLot/PKLot/{PUCPR,UFPR04,UFPR05}/{Cloudy,Rainy,Sunny}/{date}/*.jpg
Each image has a same-stem XML annotation file.
The script indexes the archive in place; it does not copy or modify source data.
"""
from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_RATIOS = (0.70, 0.15, 0.15)


def parse_annotation(xml_path: Path, image_width: int, image_height: int) -> dict:
    """Parse one PKLot XML file into validated parking-space polygons."""
    root = ET.parse(xml_path).getroot()
    spaces = []

    for node in root.findall("space"):
        space_id = node.get("id")
        occupied_raw = node.get("occupied")
        contour = node.find("contour")
        if space_id is None or contour is None:
            raise ValueError(f"Invalid space annotation in {xml_path}")
        if occupied_raw is None or str(occupied_raw).strip().lower() in {"", "unknown"}:
            occupied = None
        elif str(occupied_raw).strip().lower() in {"0", "false", "empty", "not occupied"}:
            occupied = 0
        elif str(occupied_raw).strip().lower() in {"1", "true", "occupied"}:
            occupied = 1
        else:
            raise ValueError(
                f"Unsupported occupied value {occupied_raw!r} in {xml_path}"
            )

        points = []
        for point in contour.findall("point"):
            x_raw, y_raw = point.get("x"), point.get("y")
            if x_raw is None or y_raw is None:
                raise ValueError(f"Missing contour coordinate in {xml_path}")
            x, y = float(x_raw), float(y_raw)
            if not (0 <= x < image_width and 0 <= y < image_height):
                raise ValueError(f"Out-of-bounds contour point in {xml_path}")
            points.append([round(x, 3), round(y, 3)])

        if len(points) < 3:
            raise ValueError(f"Space {space_id} has fewer than 3 contour points")

        spaces.append({
            "id": str(space_id),
            "occupied": occupied,
            "polygon": points,
        })

    if not spaces:
        raise ValueError(f"No parking spaces found in {xml_path}")

    return {"parking_lot_id": root.get("id"), "spaces": spaces}


def _split_for_dates(dates: list[str], seed: int) -> dict[str, str]:
    """Assign whole capture dates to splits, never individual adjacent frames."""
    unique_dates = sorted(set(dates))
    if len(unique_dates) < 3:
        raise ValueError(
            "Each parking-lot camera must contain at least 3 distinct dates "
            "to create train/validation/test splits without date leakage."
        )

    shuffled = unique_dates.copy()
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(n * SPLIT_RATIOS[0]))
    n_val = max(1, int(n * SPLIT_RATIOS[1]))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1

    assignments = {}
    for date in shuffled[:n_train]:
        assignments[date] = "train"
    for date in shuffled[n_train:n_train + n_val]:
        assignments[date] = "validation"
    for date in shuffled[n_train + n_val:]:
        assignments[date] = "test"
    return assignments


def build_manifest(dataset_root: Path, output_dir: Path, seed: int = 42) -> dict:
    """Index images/XML, split by lot and capture date, and write JSONL/card."""
    dataset_root = dataset_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in dataset_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found under {dataset_root}")

    parsed = []
    dates_by_lot = defaultdict(list)
    skipped = []

    for image_path in image_paths:
        xml_path = image_path.with_suffix(".xml")
        if not xml_path.is_file():
            skipped.append({"image": image_path.relative_to(dataset_root).as_posix(),
                            "reason": "missing_xml"})
            continue

        # Archive structure: lot / weather / date / image
        if len(image_path.relative_to(dataset_root).parts) < 4:
            skipped.append({"image": image_path.relative_to(dataset_root).as_posix(),
                            "reason": "unexpected_directory_layout"})
            continue
        relative = image_path.relative_to(dataset_root)
        lot_id = relative.parts[-4]
        weather = relative.parts[-3].lower()
        date = relative.parts[-2]

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            skipped.append({"image": relative.as_posix(), "reason": "unreadable_image"})
            continue
        height, width = image.shape[:2]
        annotation = parse_annotation(xml_path, width, height)

        parsed.append({
            "image": relative.as_posix(),
            "annotation": xml_path.relative_to(dataset_root).as_posix(),
            "lot_id": lot_id,
            "weather": weather,
            "date": date,
            "width": width,
            "height": height,
            "parking_lot_id": annotation["parking_lot_id"],
            "spaces": annotation["spaces"],
        })
        dates_by_lot[lot_id].append(date)

    if not parsed:
        raise ValueError("No valid image/XML pairs were found")

    split_maps = {
        lot: _split_for_dates(dates, seed)
        for lot, dates in dates_by_lot.items()
    }

    split_counts = Counter()
    class_counts = {split: Counter() for split in ("train", "validation", "test")}
    lot_counts = Counter()
    manifest_path = output_dir / "manifest.jsonl"

    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in parsed:
            split = split_maps[item["lot_id"]][item["date"]]
            record = {**item, "split": split}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            split_counts[split] += 1
            lot_counts[f'{item["lot_id"]}:{split}'] += 1
            for space in item["spaces"]:
                label = (
                    "unknown" if space["occupied"] is None
                    else "occupied" if space["occupied"] == 1
                    else "empty"
                )
                class_counts[split][label] += 1

    card = {
        "dataset": "PKLot",
        "source_url": "https://web.inf.ufpr.br/vri/databases/parking-lot-database/",
        "license": "CC BY 4.0",
        "citation": (
            "Almeida et al., PKLot – A robust dataset for parking lot "
            "classification, Expert Systems with Applications, 42(11), 2015."
        ),
        "local_dataset_root": str(dataset_root),
        "split_unit": "parking-lot camera + capture date",
        "split_seed": seed,
        "image_count": len(parsed),
        "skipped_image_count": len(skipped),
        "split_image_counts": dict(split_counts),
        "split_space_class_counts": {
            split: dict(counts) for split, counts in class_counts.items()
        },
        "lot_split_image_counts": dict(lot_counts),
        "skipped": skipped,
        "limitations": [
            "PKLot was captured at Brazilian university parking lots; it is not Cairo-local data.",
            "The split groups complete capture dates within each camera/lot to reduce temporal leakage.",
            "The current project uses empty-reference image differencing; the manifest alone does not validate that algorithm.",
            "No model metrics are produced by this preparation script.",
        ],
    }
    card_path = output_dir / "DATASET_CARD.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return {"manifest": manifest_path, "dataset_card": card_path, "card": card}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Path to the extracted PKLot directory")
    parser.add_argument("--output-dir", type=Path, default=Path("data/pklot_manifest"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = build_manifest(args.dataset_root, args.output_dir, args.seed)
    card = result["card"]
    print(f"Indexed images: {card['image_count']}")
    print(f"Skipped images: {card['skipped_image_count']}")
    print(f"Manifest: {result['manifest']}")
    print(f"Dataset card: {result['dataset_card']}")
    print("Image splits:", card["split_image_counts"])
    print("Space labels:", card["split_space_class_counts"])


if __name__ == "__main__":
    main()
