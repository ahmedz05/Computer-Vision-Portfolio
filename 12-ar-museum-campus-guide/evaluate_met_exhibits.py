"""Evaluate the existing ORB + RANSAC exhibit recognizer on Met multi-view images."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

from src.exhibit_database import ExhibitDatabase


def evaluate(manifest_path: str | Path, output_path: str | Path) -> dict:
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) < 6:
        raise ValueError("Manifest must contain at least 6 exhibit objects")

    database = ExhibitDatabase()
    registered_ids = set()
    skipped_references = 0

    for record in records:
        reference_path = (root / record["reference_image"]).resolve()
        if not reference_path.is_relative_to(root) or not reference_path.is_file():
            raise ValueError(f"Invalid or missing reference image: {record['reference_image']}")
        image = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode reference image: {reference_path}")
        metadata = {
            "id": str(record["object_id"]),
            "name": record["name"],
            "description": record["description"],
            "location": record["location"],
        }
        try:
            database.add(image, metadata)
            registered_ids.add(str(record["object_id"]))
        except ValueError:
            skipped_references += 1

    counts = Counter()
    correct_inlier_ratios = []
    predictions = []
    for record in records:
        if record["split"] != "test":
            continue
        expected_id = str(record["object_id"])
        for relative_query in record["query_images"]:
            query_path = (root / relative_query).resolve()
            if not query_path.is_relative_to(root) or not query_path.is_file():
                raise ValueError(f"Invalid or missing query image: {relative_query}")
            query = cv2.imread(str(query_path), cv2.IMREAD_COLOR)
            if query is None:
                raise ValueError(f"Could not decode query image: {query_path}")

            counts["queries"] += 1
            if expected_id not in registered_ids:
                counts["no_recognition"] += 1
                predictions.append({
                    "expected_id": expected_id,
                    "predicted_id": None,
                    "outcome": "reference_skipped",
                })
                continue

            result = database.recognize(
                query,
                min_matches=12,
                min_inliers=8,
                min_inlier_ratio=0.35,
                ratio_threshold=0.75,
                reprojection_threshold=5.0,
            )
            predicted = result.get("exhibit") if result.get("recognized") else None
            predicted_id = str(predicted["id"]) if predicted else None

            if predicted_id == expected_id:
                counts["correct"] += 1
                correct_inlier_ratios.append(float(result["inlier_ratio"]))
                outcome = "correct"
            elif predicted_id is None:
                counts["no_recognition"] += 1
                outcome = "no_recognition"
            else:
                counts["wrong_recognition"] += 1
                outcome = "wrong_recognition"

            predictions.append({
                "expected_id": expected_id,
                "predicted_id": predicted_id,
                "outcome": outcome,
                "good_matches": int(result.get("good_matches", 0)),
                "inliers": int(result.get("inliers", 0)),
                "inlier_ratio": float(result.get("inlier_ratio", 0.0)),
            })

    queries = counts["queries"]
    true_positive = counts["correct"]
    false_positive = counts["wrong_recognition"]
    false_negative = queries - true_positive
    report = {
        "dataset": "The Met Open Access — Egyptian Art multi-view subset",
        "recognizer": "existing ORB descriptors + Hamming matching + RANSAC homography",
        "registered_exhibits": len(registered_ids),
        "skipped_reference_images": skipped_references,
        "test_queries": queries,
        "correct_identifications": true_positive,
        "wrong_recognitions": false_positive,
        "no_recognition": counts["no_recognition"],
        "top1_identification_rate": true_positive / max(queries, 1),
        "precision": true_positive / max(true_positive + false_positive, 1),
        "recall": true_positive / max(true_positive + false_negative, 1),
        "mean_inlier_ratio_on_correct_matches": (
            sum(correct_inlier_ratios) / len(correct_inlier_ratios)
            if correct_inlier_ratios else 0.0
        ),
        "thresholds": {
            "min_matches": 12,
            "min_inliers": 8,
            "min_inlier_ratio": 0.35,
            "ratio_threshold": 0.75,
            "reprojection_threshold": 5.0,
        },
        "predictions": predictions,
        "limitations": [
            "This is multi-view retrieval on official museum photographs, not visitor phone-camera validation.",
            "It evaluates image recognition, not real-time AR world tracking or pose stability.",
            "The Met's selected public-domain images are CC0; the benchmark subset does not represent all Egyptian artifacts or museum lighting conditions.",
        ],
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/met_retrieval_evaluation.json"))
    args = parser.parse_args()
    report = evaluate(args.manifest, args.output)
    print(json.dumps({
        "registered_exhibits": report["registered_exhibits"],
        "test_queries": report["test_queries"],
        "correct_identifications": report["correct_identifications"],
        "wrong_recognitions": report["wrong_recognitions"],
        "no_recognition": report["no_recognition"],
        "top1_identification_rate": report["top1_identification_rate"],
        "precision": report["precision"],
        "recall": report["recall"],
    }, indent=2))


if __name__ == "__main__":
    main()
