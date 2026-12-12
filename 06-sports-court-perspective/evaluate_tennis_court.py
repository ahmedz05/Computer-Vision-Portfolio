"""Evaluate Hough court-line support against the 14 HPatches-style court keypoints."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PROJECT_ROOT.parent
for path in (PROJECT_ROOT, REPOSITORY_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.court_detector import detect_court_lines


# Point order is the 14-keypoint convention used by TennisCourtDetector.
COURT_SEGMENTS = (
    (0, 1),   # far baseline
    (2, 3),   # near baseline
    (4, 5),   # left singles sideline
    (6, 7),   # right singles sideline
    (8, 9),   # far service line
    (10, 11), # near service line
    (12, 13), # center service line
    (0, 2),   # left doubles sideline
    (1, 3),   # right doubles sideline
)


def _point_to_segment_distance(point: np.ndarray, start: np.ndarray,
                               end: np.ndarray) -> float:
    vector = end - start
    denominator = float(np.dot(vector, vector))
    if denominator <= 1e-9:
        return float(np.linalg.norm(point - start))
    ratio = float(np.dot(point - start, vector) / denominator)
    ratio = min(1.0, max(0.0, ratio))
    projection = start + ratio * vector
    return float(np.linalg.norm(point - projection))


def _clip_segment_to_image(start: np.ndarray, end: np.ndarray,
                           width: int, height: int):
    """Clip a line segment to the visible image rectangle (Liang-Barsky)."""
    x0, y0 = map(float, start)
    x1, y1 = map(float, end)
    dx, dy = x1 - x0, y1 - y0
    u_min, u_max = 0.0, 1.0
    bounds = (
        (-dx, x0),
        (dx, width - 1 - x0),
        (-dy, y0),
        (dy, height - 1 - y0),
    )
    for p, q in bounds:
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        ratio = q / p
        if p < 0:
            u_min = max(u_min, ratio)
        else:
            u_max = min(u_max, ratio)
        if u_min > u_max:
            return None
    clipped_start = np.array([x0 + u_min * dx, y0 + u_min * dy], dtype=np.float32)
    clipped_end = np.array([x0 + u_max * dx, y0 + u_max * dy], dtype=np.float32)
    if np.linalg.norm(clipped_end - clipped_start) < 1.0:
        return None
    return clipped_start, clipped_end


def _sample_segment(start: np.ndarray, end: np.ndarray,
                    count: int) -> np.ndarray:
    ratios = np.linspace(0.05, 0.95, count, dtype=np.float32)
    return start[None, :] + ratios[:, None] * (end - start)[None, :]


def score_lines(lines: np.ndarray, keypoints: list[list[float]],
                distance_threshold: float = 8.0,
                samples_per_segment: int = 40,
                image_width: int | None = None,
                image_height: int | None = None) -> dict:
    points = np.asarray(keypoints, dtype=np.float32)
    if points.shape != (14, 2) or not np.isfinite(points).all():
        raise ValueError("Expected exactly 14 finite 2D court keypoints")
    lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)

    predicted_segments = [
        (line[:2], line[2:]) for line in lines
        if np.linalg.norm(line[2:] - line[:2]) >= 10
    ]
    ground_truth_segments = [
        (points[first], points[second]) for first, second in COURT_SEGMENTS
    ]
    original_ground_truth_count = len(ground_truth_segments)
    if image_width is not None and image_height is not None:
        ground_truth_segments = [
            clipped for start, end in ground_truth_segments
            if (clipped := _clip_segment_to_image(
                start, end, image_width, image_height
            )) is not None
        ]

    gt_hits = 0
    gt_total = 0
    per_line_recall = []
    for start, end in ground_truth_segments:
        samples = _sample_segment(start, end, samples_per_segment)
        hits = 0
        for point in samples:
            nearest = min(
                (_point_to_segment_distance(point, a, b) for a, b in predicted_segments),
                default=float("inf"),
            )
            hits += nearest <= distance_threshold
        gt_hits += hits
        gt_total += len(samples)
        per_line_recall.append(hits / len(samples))

    predicted_hits = 0
    predicted_total = 0
    for start, end in predicted_segments:
        samples = _sample_segment(start, end, max(10, int(np.linalg.norm(end - start) / 10)))
        for point in samples:
            nearest = min(
                (_point_to_segment_distance(point, a, b) for a, b in ground_truth_segments),
                default=float("inf"),
            )
            predicted_hits += nearest <= distance_threshold
            predicted_total += 1

    recall = gt_hits / max(gt_total, 1)
    precision = predicted_hits / max(predicted_total, 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "ground_truth_line_recall": recall,
        "predicted_line_precision": precision,
        "line_support_f1": f1,
        "per_ground_truth_line_recall": per_line_recall,
        "detected_line_count": int(len(predicted_segments)),
        "ground_truth_line_count": len(ground_truth_segments),
        "offscreen_or_degenerate_ground_truth_lines": (
            original_ground_truth_count - len(ground_truth_segments)
        ),
    }


def evaluate(manifest_path: str | Path, dataset_root: str | Path,
             output_path: str | Path | None, split: str = "test",
             distance_threshold: float = 8.0,
             samples_per_segment: int = 40,
             detector_params: dict | None = None) -> dict:
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    manifest_path = Path(manifest_path)
    dataset_root = Path(dataset_root).resolve()
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [record for record in records if record["split"] == split]
    if not selected:
        raise ValueError(f"No records found for split {split}")

    detector_params = detector_params or {}
    allowed_params = {
        "canny_low", "canny_high", "hough_threshold",
        "min_line_length", "max_line_gap",
    }
    if set(detector_params) - allowed_params:
        raise ValueError("Unsupported court detector parameter")
    frame_scores = []
    for record in selected:
        image_path = (dataset_root / record["image_path"]).resolve()
        if not image_path.is_relative_to(dataset_root) or not image_path.is_file():
            raise ValueError(f"Invalid or missing court image: {record['image_path']}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode court image: {record['image_path']}")
        lines = detect_court_lines(image, **detector_params)
        score = score_lines(
            lines,
            record["court_points"],
            distance_threshold=distance_threshold,
            samples_per_segment=samples_per_segment,
            image_width=image.shape[1],
            image_height=image.shape[0],
        )
        frame_scores.append({
            "frame_id": record["frame_id"],
            "sequence_id": record["sequence_id"],
            **score,
        })

    keys = (
        "ground_truth_line_recall",
        "predicted_line_precision",
        "line_support_f1",
    )
    report = {
        "dataset": "Tennis Court Keypoints Dataset",
        "split": split,
        "frames": len(frame_scores),
        "sequences": len({item["sequence_id"] for item in frame_scores}),
        "distance_threshold_px": distance_threshold,
        "samples_per_ground_truth_segment": samples_per_segment,
        "detector_params": detector_params or {
            "canny_low": 50, "canny_high": 150,
            "hough_threshold": 45, "min_line_length": 35, "max_line_gap": 15,
        },
        "aggregate": {
            key: float(np.mean([item[key] for item in frame_scores]))
            for key in keys
        },
        "per_frame": frame_scores,
        "limitations": [
            "This evaluates line-segment support against keypoint-derived ground-truth court lines, not learned keypoint localization.",
            "The selected video IDs are split-disjoint, unlike the provider's original frame-level split.",
            "The source consists of broadcast tennis footage and is not local sports-court validation.",
            "The dataset mirror declares MIT, but source YouTube video rights may vary.",
        ],
    }
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/tennis_court_evaluation.json"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--distance-threshold", type=float, default=8.0)
    parser.add_argument("--samples-per-segment", type=int, default=40)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    detector_params = None
    if args.config is not None:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        detector_params = config["detector_params"]
    report = evaluate(
        args.manifest, args.root, args.output, args.split,
        args.distance_threshold, args.samples_per_segment, detector_params,
    )
    print(json.dumps({
        "split": report["split"],
        "frames": report["frames"],
        "sequences": report["sequences"],
        "aggregate": report["aggregate"],
    }, indent=2))


if __name__ == "__main__":
    main()
