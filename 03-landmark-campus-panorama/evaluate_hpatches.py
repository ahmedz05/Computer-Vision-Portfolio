"""Evaluate the existing SIFT/ORB panorama homography pipeline on HPatches."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from src.panorama import (
    detect_and_describe,
    estimate_homography,
    match_features,
)


def evaluate(manifest_path: str | Path, dataset_root: str | Path,
             output_path: str | Path) -> dict:
    manifest_path = Path(manifest_path)
    dataset_root = Path(dataset_root).resolve()
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("HPatches test manifest is empty")

    errors_px = []
    errors_normalized = []
    inlier_ratios = []
    quality_errors_px = []
    quality_errors_normalized = []
    outcomes = []

    for record in records:
        image1_path = (dataset_root / record["image1"]).resolve()
        image2_path = (dataset_root / record["image2"]).resolve()
        if not image1_path.is_relative_to(dataset_root) or not image2_path.is_relative_to(dataset_root):
            raise ValueError("Image path escapes HPatches dataset root")
        image1 = cv2.imread(str(image1_path), cv2.IMREAD_COLOR)
        image2 = cv2.imread(str(image2_path), cv2.IMREAD_COLOR)
        if image1 is None or image2 is None:
            raise ValueError(f"Could not decode pair {record['pair_id']}")

        try:
            keypoints1, descriptors1 = detect_and_describe(image1)
            keypoints2, descriptors2 = detect_and_describe(image2)
            matches = match_features(descriptors1, descriptors2)
            estimated_h, inlier_mask = estimate_homography(
                keypoints1, keypoints2, matches
            )
            ground_truth_1_to_2 = np.asarray(record["homography"], dtype=np.float64)
            ground_truth_2_to_1 = np.linalg.inv(ground_truth_1_to_2)

            height1, width1 = image1.shape[:2]
            height2, width2 = image2.shape[:2]
            corners2 = np.float32([
                [0, 0],
                [width2 - 1, 0],
                [width2 - 1, height2 - 1],
                [0, height2 - 1],
            ]).reshape(-1, 1, 2)
            predicted_corners = cv2.perspectiveTransform(corners2, estimated_h)
            expected_corners = cv2.perspectiveTransform(corners2, ground_truth_2_to_1)
            corner_distances = np.linalg.norm(
                predicted_corners.reshape(-1, 2) - expected_corners.reshape(-1, 2),
                axis=1,
            )
            error_px = float(np.mean(corner_distances))
            diagonal = math.hypot(width1, height1)
            normalized_error = error_px / max(diagonal, 1.0)
            inlier_count = int(np.asarray(inlier_mask).sum())
            inlier_ratio = float(np.asarray(inlier_mask).mean())
            quality_accepted = inlier_count >= 8 and inlier_ratio >= 0.35
            errors_px.append(error_px)
            errors_normalized.append(normalized_error)
            inlier_ratios.append(inlier_ratio)
            if quality_accepted:
                quality_errors_px.append(error_px)
                quality_errors_normalized.append(normalized_error)
            outcomes.append({
                "pair_id": record["pair_id"],
                "scene_id": record["scene_id"],
                "estimated": True,
                "good_matches": len(matches),
                "inliers": inlier_count,
                "inlier_ratio": inlier_ratio,
                "quality_accepted": quality_accepted,
                "mean_corner_error_px": error_px,
                "normalized_corner_error": normalized_error,
            })
        except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
            outcomes.append({
                "pair_id": record["pair_id"],
                "scene_id": record["scene_id"],
                "estimated": False,
                "error": str(error),
            })

    attempted = len(records)
    estimated = len(errors_px)
    report = {
        "dataset": "HPatches full image sequences",
        "pipeline": "existing SIFT/ORB + Lowe ratio test + RANSAC homography",
        "test_pairs": attempted,
        "successful_homography_estimates": estimated,
        "failed_estimates": attempted - estimated,
        "estimation_success_rate": estimated / max(attempted, 1),
        "mean_corner_reprojection_error_px": float(np.mean(errors_px)) if errors_px else None,
        "median_corner_reprojection_error_px": float(np.median(errors_px)) if errors_px else None,
        "mean_normalized_corner_error": float(np.mean(errors_normalized)) if errors_normalized else None,
        "fraction_with_error_below_1pct_image_diagonal": (
            sum(value < 0.01 for value in errors_normalized) / max(estimated, 1)
        ),
        "mean_ransac_inlier_ratio": float(np.mean(inlier_ratios)) if inlier_ratios else None,
        "quality_gate": {
            "minimum_inliers": 8,
            "minimum_inlier_ratio": 0.35,
            "accepted_pairs": len(quality_errors_px),
            "acceptance_rate": len(quality_errors_px) / max(estimated, 1),
            "mean_corner_reprojection_error_px": (
                float(np.mean(quality_errors_px)) if quality_errors_px else None
            ),
            "median_corner_reprojection_error_px": (
                float(np.median(quality_errors_px)) if quality_errors_px else None
            ),
            "p90_corner_reprojection_error_px": (
                float(np.percentile(quality_errors_px, 90)) if quality_errors_px else None
            ),
            "fraction_with_error_below_1pct_image_diagonal": (
                sum(value < 0.01 for value in quality_errors_normalized)
                / max(len(quality_errors_normalized), 1)
            ),
        },
        "homography_direction": "target image to reference image; ground truth is inverted from H_1_X",
        "per_pair": outcomes,
        "limitations": [
            "The metric evaluates homography geometry only; it does not score panorama seam quality or visual blending.",
            "The dataset contains planar-dominant scenes and does not establish performance on non-planar campus scenes.",
            "Underlying image rights vary by source; images are not redistributed.",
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
    parser.add_argument("--output", type=Path, default=Path("outputs/hpatches_evaluation.json"))
    args = parser.parse_args()
    report = evaluate(args.manifest, args.root, args.output)
    print(json.dumps({
        "test_pairs": report["test_pairs"],
        "successful_homography_estimates": report["successful_homography_estimates"],
        "estimation_success_rate": report["estimation_success_rate"],
        "mean_corner_reprojection_error_px": report["mean_corner_reprojection_error_px"],
        "median_corner_reprojection_error_px": report["median_corner_reprojection_error_px"],
        "mean_normalized_corner_error": report["mean_normalized_corner_error"],
        "mean_ransac_inlier_ratio": report["mean_ransac_inlier_ratio"],
        "quality_gate": report["quality_gate"],
    }, indent=2))


if __name__ == "__main__":
    main()
