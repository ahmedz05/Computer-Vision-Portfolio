"""HAJJv2 annotation loading and detector-count evaluation helpers."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REQUIRED_COLUMNS = {"video_id", "time_s", "gt_count"}


def load_annotations(csv_path: str | Path) -> list[dict]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(
                "Annotation CSV must contain columns: "
                + ", ".join(sorted(REQUIRED_COLUMNS))
            )
        for line_number, row in enumerate(reader, start=2):
            video_id = (row.get("video_id") or "").strip()
            if not video_id:
                raise ValueError(f"Missing video_id on CSV line {line_number}")
            try:
                time_s = float(row["time_s"])
                gt_count = int(row["gt_count"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid time_s or gt_count on CSV line {line_number}"
                ) from exc
            if not math.isfinite(time_s) or time_s < 0 or gt_count < 0:
                raise ValueError(f"Out-of-range annotation on CSV line {line_number}")
            rows.append({"video_id": video_id, "time_s": time_s, "gt_count": gt_count})
    if not rows:
        raise ValueError("Annotation CSV contains no data rows")
    return rows


def regression_metrics(ground_truth: list[int], predictions: list[int]) -> dict:
    if len(ground_truth) != len(predictions) or not ground_truth:
        raise ValueError("Ground truth and predictions must be non-empty and equal length")
    truth = np.asarray(ground_truth, dtype=np.float64)
    errors = np.asarray(predictions, dtype=np.float64) - truth
    absolute = np.abs(errors)
    return {
        "frames_evaluated": int(len(errors)),
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mean_error_bias": float(np.mean(errors)),
        "within_10_percent": float(
            np.mean(absolute <= np.maximum(1.0, truth * 0.10))
        ),
    }


def evaluate_annotations(annotations: list[dict], video_dir: str | Path, detector) -> dict:
    video_dir = Path(video_dir)
    captures = {}
    truth, predictions = [], []
    per_video = defaultdict(lambda: {"ground_truth": [], "predictions": []})
    try:
        for annotation in annotations:
            video_id = annotation["video_id"]
            if video_id not in captures:
                video_path = video_dir / f"{video_id}.mp4"
                if not video_path.is_file():
                    raise FileNotFoundError(f"Video for annotation not found: {video_path}")
                capture = cv2.VideoCapture(str(video_path))
                if not capture.isOpened():
                    raise RuntimeError(f"Could not open video: {video_path}")
                captures[video_id] = capture
            capture = captures[video_id]
            capture.set(cv2.CAP_PROP_POS_MSEC, annotation["time_s"] * 1000.0)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(
                    f"Could not read {video_id} at {annotation['time_s']} seconds"
                )
            prediction = len(detector.detect(frame))
            gt = annotation["gt_count"]
            truth.append(gt)
            predictions.append(prediction)
            per_video[video_id]["ground_truth"].append(gt)
            per_video[video_id]["predictions"].append(prediction)
    finally:
        for capture in captures.values():
            capture.release()
    return {
        "overall": regression_metrics(truth, predictions),
        "per_video": {
            video_id: regression_metrics(values["ground_truth"], values["predictions"])
            for video_id, values in sorted(per_video.items())
        },
        "evaluation_protocol": (
            "One detector inference per annotated timestamp; video-level split is "
            "preserved by the supplied annotation CSV. Predictions are raw detected "
            "person counts and are not calibrated density-per-area estimates."
        ),
    }
