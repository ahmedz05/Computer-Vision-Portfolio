"""Evaluate 3D apple diameter estimators on PFuji-Size point clouds."""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


EXTENT_QUANTILES = ((0.01, 0.99), (0.02, 0.98), (0.05, 0.95))
RADIAL_QUANTILES = (0.95, 0.98, 0.99)


def split_apple_ids(records: list[dict], seed: int = 42) -> dict[str, str]:
    """Create deterministic specimen-disjoint splits, stratified by collection group."""
    grouped = defaultdict(list)
    for record in records:
        apple_id = record["apple_id"]
        group = "_".join(apple_id.split("_")[:2])
        grouped[group].append(apple_id)

    rng = random.Random(seed)
    split_map = {}
    for apple_ids in grouped.values():
        apple_ids = sorted(apple_ids)
        rng.shuffle(apple_ids)
        count = len(apple_ids)
        train_end = max(1, int(count * 0.70))
        val_end = max(train_end + 1, int(count * 0.85))
        val_end = min(val_end, count - 1)
        for index, apple_id in enumerate(apple_ids):
            split_map[apple_id] = (
                "train" if index < train_end
                else "val" if index < val_end
                else "test"
            )
    if set(split_map.values()) != {"train", "val", "test"}:
        raise ValueError("PFuji split must contain train, val, and test specimens")
    return split_map


def read_ground_truth(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            apple_id = row["Apple_ID"].replace("\\_", "_")
            records.append({
                "apple_id": apple_id,
                "diameter_mm": float(row["Diameter [mm]"]),
                "center_m": [
                    float(row["Apple centre X [m]"]),
                    float(row["Apple centre Y [m]"]),
                    float(row["Apple centre Z [m]"]),
                ],
            })
    if not records:
        raise ValueError("PFuji ground-truth file is empty")
    return records


def load_xyz(payload: bytes) -> np.ndarray:
    points = np.loadtxt(io.BytesIO(payload), usecols=(0, 1, 2), dtype=np.float32)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 30:
        raise ValueError("Point cloud has fewer than 30 valid XYZ points")
    return points


def estimate_candidates(points_m: np.ndarray) -> dict[str, float]:
    """Return robust extent/radial/PCA diameter candidates in millimetres."""
    points = np.asarray(points_m, dtype=np.float32).reshape(-1, 3)
    candidates = {}

    for low, high in EXTENT_QUANTILES:
        quantiles = np.quantile(points, [low, high], axis=0)
        extents = quantiles[1] - quantiles[0]
        tag = f"q{int(low * 100):02d}_{int(high * 100):02d}"
        candidates[f"xy_mean_extent_{tag}"] = float(np.mean(extents[:2]) * 1000)
        candidates[f"xy_max_extent_{tag}"] = float(np.max(extents[:2]) * 1000)

        centered = points - np.median(points, axis=0, keepdims=True)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        projected = centered @ axes.T
        pca_quantiles = np.quantile(projected, [low, high], axis=0)
        pca_extents = np.sort(pca_quantiles[1] - pca_quantiles[0])
        candidates[f"pca_mean_smallest2_{tag}"] = float(
            np.mean(pca_extents[:2]) * 1000
        )
        candidates[f"pca_mean_largest2_{tag}"] = float(
            np.mean(pca_extents[1:]) * 1000
        )
        candidates[f"pca_largest_{tag}"] = float(pca_extents[-1] * 1000)

    xy_center = np.median(points[:, :2], axis=0)
    radial = np.linalg.norm(points[:, :2] - xy_center, axis=1)
    for quantile in RADIAL_QUANTILES:
        candidates[f"xy_radial_q{int(quantile * 100):02d}"] = float(
            2 * np.quantile(radial, quantile) * 1000
        )

    return candidates


def regression_metrics(ground_truth: list[float], predictions: list[float]) -> dict:
    truth = np.asarray(ground_truth, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    errors = predicted - truth
    absolute = np.abs(errors)
    denominator = float(np.sum((truth - np.mean(truth)) ** 2))
    return {
        "specimens": int(len(truth)),
        "mae_mm": float(np.mean(absolute)),
        "rmse_mm": float(np.sqrt(np.mean(errors ** 2))),
        "mape_percent": float(np.mean(absolute / np.maximum(truth, 1e-9)) * 100),
        "bias_mm": float(np.mean(errors)),
        "r2": float(1 - np.sum(errors ** 2) / denominator) if denominator > 0 else None,
        "within_5mm_percent": float(np.mean(absolute <= 5) * 100),
        "within_10mm_percent": float(np.mean(absolute <= 10) * 100),
    }


def evaluate(dataset_root: str | Path, output_path: str | Path,
             seed: int = 42) -> dict:
    root = Path(dataset_root).resolve()
    archive_path = root / "3-apple_point_clouds.zip"
    ground_truth_path = root / "4-apples_GT_diameter_and_centre.txt"
    if not archive_path.is_file() or not ground_truth_path.is_file():
        raise FileNotFoundError("PFuji point-cloud archive and ground-truth file are required")

    records = read_ground_truth(ground_truth_path)
    split_map = split_apple_ids(records, seed)
    predictions = []

    with zipfile.ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        for record in records:
            apple_id = record["apple_id"]
            member = f"3-apple_point_clouds/{apple_id}.txt"
            if member not in members:
                raise FileNotFoundError(f"Point cloud missing for {apple_id}: {member}")
            points = load_xyz(archive.read(member))
            candidates = estimate_candidates(points)
            predictions.append({
                **record,
                "source_group": "_".join(apple_id.split("_")[:2]),
                "split": split_map[apple_id],
                "point_count": int(len(points)),
                "candidate_predictions_mm": candidates,
            })

    candidate_names = sorted(predictions[0]["candidate_predictions_mm"])
    validation_trials = []
    for candidate in candidate_names:
        selected = [row for row in predictions if row["split"] == "val"]
        metrics = regression_metrics(
            [row["diameter_mm"] for row in selected],
            [row["candidate_predictions_mm"][candidate] for row in selected],
        )
        validation_trials.append({
            "candidate": candidate,
            "validation_metrics": metrics,
        })
    best = min(
        validation_trials,
        key=lambda trial: (
            trial["validation_metrics"]["mae_mm"],
            trial["validation_metrics"]["mape_percent"],
        ),
    )
    best_candidate = best["candidate"]

    def metrics_for(split):
        selected = [row for row in predictions if row["split"] == split]
        overall = regression_metrics(
            [row["diameter_mm"] for row in selected],
            [row["candidate_predictions_mm"][best_candidate] for row in selected],
        )
        by_group = {}
        for group in sorted({row["source_group"] for row in selected}):
            group_rows = [row for row in selected if row["source_group"] == group]
            by_group[group] = regression_metrics(
                [row["diameter_mm"] for row in group_rows],
                [row["candidate_predictions_mm"][best_candidate] for row in group_rows],
            )
        return {"overall": overall, "by_source_group": by_group}

    dataset_card = {
        "dataset": "PFuji-Size / Fuji-SfM",
        "source": "https://zenodo.org/records/4723302",
        "doi": "10.5281/zenodo.4723302",
        "data_license": "CC BY-NC-SA 4.0; research/education only; no commercial use",
        "apple_count": len(records),
        "point_cloud_count": len(predictions),
        "split_unit": "unique Apple_ID specimen, stratified by first two ID components",
        "split_counts": {
            split: sum(value == split for value in split_map.values())
            for split in ("train", "val", "test")
        },
        "source_group_counts": dict(CounterLike(
            row["source_group"] for row in records
        )),
        "point_cloud_coordinates": "XYZ in metres; RGB/normals columns ignored",
        "ground_truth": "Measured fruit diameter in millimetres",
        "scope": (
            "This benchmarks 3D point-cloud diameter estimators. It is a "
            "complementary 3D extension and not direct validation of the "
            "existing 2D calibrated-image sizer."
        ),
        "limitations": [
            "The fruit are Fuji apples from Spanish orchard/laboratory collections, not Egyptian produce.",
            "The specimen split is stratified within collection groups; it is not an orchard-disjoint external validation.",
            "The dataset is non-commercial under CC BY-NC-SA 4.0.",
            "The provided apple-centre coordinates are not used by the estimators; point-cloud centering is estimated from points.",
        ],
    }

    report = {
        "dataset": dataset_card,
        "selected_candidate": best_candidate,
        "validation_tuning": validation_trials,
        "validation": metrics_for("val"),
        "test": metrics_for("test"),
        "per_specimen": [
            {
                "apple_id": row["apple_id"],
                "source_group": row["source_group"],
                "split": row["split"],
                "point_count": row["point_count"],
                "ground_truth_diameter_mm": row["diameter_mm"],
                "estimated_diameter_mm": row["candidate_predictions_mm"][best_candidate],
                "absolute_error_mm": abs(
                    row["candidate_predictions_mm"][best_candidate] - row["diameter_mm"]
                ),
            }
            for row in predictions
        ],
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    card_path = output_path.with_name("PFUJI_DATASET_CARD.json")
    card_path.write_text(json.dumps(dataset_card, indent=2), encoding="utf-8")
    return report


class CounterLike(dict):
    def __init__(self, values):
        from collections import Counter
        super().__init__(Counter(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/pfuji_evaluation.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = evaluate(args.root, args.output, args.seed)
    print(json.dumps({
        "selected_candidate": report["selected_candidate"],
        "validation": report["validation"]["overall"],
        "test": report["test"]["overall"],
    }, indent=2))


if __name__ == "__main__":
    main()
