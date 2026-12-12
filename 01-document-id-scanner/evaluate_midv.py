"""Evaluate the existing contour-based scanner on MIDV-500 corner ground truth."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from scanner import find_document_contour, order_points


CONDITIONS = {
    "TS": "table",
    "TA": "table",
    "KS": "keyboard",
    "KA": "keyboard",
    "HS": "hand",
    "HA": "hand",
    "PS": "partial",
    "PA": "partial",
    "CS": "clutter",
    "CA": "clutter",
}


def evaluate(manifest_path: str | Path, dataset_root: str | Path,
             output_path: str | Path, max_frames_per_video: int = 5) -> dict:
    if max_frames_per_video < 1:
        raise ValueError("max_frames_per_video must be positive")
    manifest_path = Path(manifest_path)
    dataset_root = Path(dataset_root).resolve()
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("MIDV test manifest is empty")

    grouped = defaultdict(list)
    for record in records:
        grouped[record["video_id"]].append(record)

    selected = []
    for video_id, video_records in sorted(grouped.items()):
        video_records.sort(key=lambda item: item["image_path"])
        if len(video_records) > max_frames_per_video:
            indices = np.linspace(
                0, len(video_records) - 1, max_frames_per_video, dtype=int
            )
            video_records = [video_records[index] for index in indices]
        selected.extend(video_records)

    outcomes = []
    errors_px = []
    errors_normalized = []
    condition_counts = Counter()
    condition_success = Counter()

    for record in selected:
        image_path = (dataset_root / record["image_path"]).resolve()
        if not image_path.is_relative_to(dataset_root) or not image_path.is_file():
            raise ValueError(f"Invalid or missing MIDV frame: {record['image_path']}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode MIDV frame: {record['image_path']}")

        condition_code = Path(record["video_id"]).name[:2].upper()
        condition = CONDITIONS.get(condition_code, "unknown")
        condition_counts[condition] += 1
        try:
            predicted = order_points(find_document_contour(image))
            expected = order_points(np.asarray(record["corner_points"], dtype=np.float32))
            distances = np.linalg.norm(predicted - expected, axis=1)
            error_px = float(np.mean(distances))
            height, width = image.shape[:2]
            normalized = error_px / max(math.hypot(width, height), 1.0)
            errors_px.append(error_px)
            errors_normalized.append(normalized)
            condition_success[condition] += 1
            outcomes.append({
                "video_id": record["video_id"],
                "document_id": record["document_id"],
                "condition": condition,
                "detected": True,
                "mean_corner_error_px": error_px,
                "normalized_corner_error": normalized,
            })
        except (ValueError, cv2.error) as error:
            outcomes.append({
                "video_id": record["video_id"],
                "document_id": record["document_id"],
                "condition": condition,
                "detected": False,
                "error": str(error),
            })

    total = len(selected)
    detected = len(errors_px)
    per_condition = {}
    for condition, count in condition_counts.items():
        per_condition[condition] = {
            "frames": count,
            "detected": condition_success[condition],
            "detection_rate": condition_success[condition] / max(count, 1),
        }

    report = {
        "dataset": "MIDV-500",
        "pipeline": "existing Canny/morphology/contour quadrilateral detector",
        "sampled_test_frames": total,
        "detected_frames": detected,
        "failed_detections": total - detected,
        "detection_rate": detected / max(total, 1),
        "mean_corner_error_px": float(np.mean(errors_px)) if errors_px else None,
        "median_corner_error_px": float(np.median(errors_px)) if errors_px else None,
        "mean_normalized_corner_error": float(np.mean(errors_normalized)) if errors_normalized else None,
        "fraction_with_error_below_1pct_image_diagonal": (
            sum(value < 0.01 for value in errors_normalized) / max(detected, 1)
        ),
        "per_condition": per_condition,
        "sampling": f"At most {max_frames_per_video} evenly spaced annotated frames per test video.",
        "privacy_scope": "Only corner geometry is evaluated; no OCR or identity fields are extracted.",
        "outcomes": outcomes,
        "limitations": [
            "MIDV-500 uses older mobile devices and document designs from multiple countries.",
            "The benchmark does not establish performance on modern phones or Egyptian documents.",
            "Source-image rights are source-specific; raw frames are not redistributed.",
        ],
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/midv_evaluation.json"))
    parser.add_argument("--max-frames-per-video", type=int, default=5)
    args = parser.parse_args()
    report = evaluate(
        args.manifest, args.root, args.output, args.max_frames_per_video
    )
    print(json.dumps({
        "sampled_test_frames": report["sampled_test_frames"],
        "detection_rate": report["detection_rate"],
        "mean_corner_error_px": report["mean_corner_error_px"],
        "median_corner_error_px": report["median_corner_error_px"],
        "mean_normalized_corner_error": report["mean_normalized_corner_error"],
        "per_condition": report["per_condition"],
    }, indent=2))


if __name__ == "__main__":
    main()
