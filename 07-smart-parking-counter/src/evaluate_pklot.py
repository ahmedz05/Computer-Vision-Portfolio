"""Run a date-grouped, empty-reference baseline evaluation on PKLot.

Run from 07-smart-parking-counter:
    python -m src.evaluate_pklot --dataset-root data/PKLot/PKLot/PKLot --max-images 200
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2

from src.parking_counter import analyze_parking
from src.pklot_dataset import evaluate_pklot_predictions, parse_pklot_annotation


def _metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict:
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "evaluated_spaces": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "overall_error_rate": (fp + fn) / total if total else 0.0,
    }


def evaluate_dataset(
    dataset_root,
    max_images: int = 200,
    pixel_threshold: int = 25,
    occupancy_threshold: float = 0.12,
    cameras: list[str] | None = None,
) -> dict:
    """Evaluate the difference baseline against paired PKLot XML annotations.

    Each date/camera folder uses one fully-empty annotated frame as its
    reference. This avoids mixing different camera viewpoints, but lighting
    changes can still affect the baseline. The image limit makes the first
    run practical on the full PKLot archive.
    """
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"PKLot dataset directory not found: {dataset_root}")
    if max_images < 0:
        raise ValueError("max_images must be zero (unlimited) or positive")

    camera_filter = {name.upper() for name in cameras} if cameras else None
    grouped = defaultdict(list)
    for xml_path in sorted(dataset_root.rglob("*.xml")):
        image_path = xml_path.with_suffix(".jpg")
        if image_path.is_file():
            grouped[xml_path.parent].append((image_path, xml_path))

    if camera_filter:
        grouped = defaultdict(list, {
            folder: pairs for folder, pairs in grouped.items()
            if folder.relative_to(dataset_root).parts
            and folder.relative_to(dataset_root).parts[0].upper() in camera_filter
        })

    if not grouped:
        raise ValueError(f"No matching JPG/XML pairs found under {dataset_root}")

    tp = tn = fp = fn = 0
    evaluated_images = 0
    skipped_groups = 0
    skipped_images = 0
    reference_images_excluded = 0
    per_image = []

    for folder in sorted(grouped):
        pairs = grouped[folder]
        reference_pair = None
        reference_image = None

        for image_path, xml_path in pairs:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            try:
                annotation = parse_pklot_annotation(xml_path, image.shape)
            except ValueError:
                continue
            if (
                annotation["occupied_spaces"] == 0
                and annotation["unknown_spaces"] == 0
                and annotation["total_spaces"] > 0
            ):
                reference_pair = (image_path, xml_path)
                reference_image = image
                break

        if reference_pair is None:
            skipped_groups += 1
            continue

        reference_annotation = parse_pklot_annotation(
            reference_pair[1], reference_image.shape
        )
        spaces = reference_annotation["spaces"]

        for image_path, xml_path in pairs:
            # The empty reference is calibration data, not an evaluation sample.
            if image_path == reference_pair[0]:
                reference_images_excluded += 1
                continue
            if max_images and evaluated_images >= max_images:
                break
            current_image = cv2.imread(str(image_path))
            if current_image is None:
                skipped_images += 1
                continue
            try:
                annotation = parse_pklot_annotation(xml_path, current_image.shape)
                analysis = analyze_parking(
                    current_image,
                    reference_image,
                    spaces,
                    pixel_threshold=pixel_threshold,
                    occupancy_threshold=occupancy_threshold,
                )
                predictions = {
                    item["id"]: item["status"] for item in analysis["spaces"]
                }
                metrics = evaluate_pklot_predictions(predictions, annotation)
            except (ValueError, cv2.error):
                skipped_images += 1
                continue

            tp += metrics["true_positive"]
            tn += metrics["true_negative"]
            fp += metrics["false_positive"]
            fn += metrics["false_negative"]
            evaluated_images += 1
            per_image.append({
                "image": str(image_path.relative_to(dataset_root)),
                "reference": str(reference_pair[0].relative_to(dataset_root)),
                "evaluated_spaces": metrics["evaluated_spaces"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            })

        if max_images and evaluated_images >= max_images:
            break

    if evaluated_images == 0:
        raise RuntimeError(
            "No images could be evaluated. Check the dataset path and annotations."
        )

    return {
        "dataset_root": str(dataset_root),
        "method": "same-camera-and-date empty-reference pixel difference baseline",
        "camera_filter": sorted(camera_filter) if camera_filter else "all",
        "pixel_threshold": pixel_threshold,
        "occupancy_threshold": occupancy_threshold,
        "evaluated_images": evaluated_images,
        "skipped_images": skipped_images,
        "reference_images_excluded": reference_images_excluded,
        "date_camera_groups_without_empty_reference": skipped_groups,
        "aggregate": _metrics_from_counts(tp, tn, fp, fn),
        "per_image": per_image,
        "evaluation_note": (
            "Exploratory baseline only. The empty reference is selected within "
            "each camera/date folder; illumination and weather changes can still "
            "cause errors. Use date-grouped held-out evaluation for final claims."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/PKLot/PKLot/PKLot"),
        help="Directory containing camera folders (for example PUCPR, UFPR04).",
    )
    parser.add_argument(
        "--max-images", type=int, default=200,
        help="Maximum images across selected cameras; use 0 for all images.",
    )
    parser.add_argument(
        "--camera", action="append", dest="cameras",
        help="Camera folder to include; repeat for multiple cameras.",
    )
    parser.add_argument("--pixel-threshold", type=int, default=25)
    parser.add_argument("--occupancy-threshold", type=float, default=0.12)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/pklot_evaluation.json"),
    )
    args = parser.parse_args()

    report = evaluate_dataset(
        args.dataset_root,
        max_images=args.max_images,
        pixel_threshold=args.pixel_threshold,
        occupancy_threshold=args.occupancy_threshold,
        cameras=args.cameras,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "evaluated_images": report["evaluated_images"],
        "skipped_images": report["skipped_images"],
        "reference_images_excluded": report["reference_images_excluded"],
        "groups_without_empty_reference": report[
            "date_camera_groups_without_empty_reference"
        ],
        "aggregate": report["aggregate"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
