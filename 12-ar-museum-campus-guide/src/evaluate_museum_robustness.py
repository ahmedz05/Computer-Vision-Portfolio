"""Controlled synthetic robustness evaluation for the Cleveland Museum catalog.

Run from the portfolio root:
    python .\\12-ar-museum-campus-guide\\src\\evaluate_museum_robustness.py
These queries are transformed copies of catalog references, not real museum photos.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.exhibit_database import ExhibitDatabase


def rotate(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 4.0, 1.0)
    return cv2.warpAffine(
        image, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def adjust_brightness_contrast(image: np.ndarray) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=1.12, beta=12)


def perspective_warp(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    source = np.float32([
        [0, 0], [width - 1, 0],
        [width - 1, height - 1], [0, height - 1],
    ])
    dx = max(2.0, width * 0.025)
    dy = max(2.0, height * 0.025)
    destination = np.float32([
        [dx, dy], [width - 1 - dx, 0],
        [width - 1, height - 1 - dy], [0, height - 1],
    ])
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(
        image, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )


def gaussian_blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (3, 3), 0.6)


def build_negative_queries(shape: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """Create non-exhibit controls to check whether the catalog rejects them."""
    height, width, _ = shape
    rng = np.random.default_rng(20261214)
    noise = rng.integers(0, 256, shape, dtype=np.uint8)

    gradient_row = np.linspace(0, 255, width, dtype=np.uint8)
    gradient = cv2.cvtColor(np.tile(gradient_row, (height, 1)), cv2.COLOR_GRAY2BGR)

    cell = max(8, min(height, width) // 16)
    yy, xx = np.indices((height, width))
    checker = (((xx // cell) + (yy // cell)) % 2 * 255).astype(np.uint8)
    checker = cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR)

    return {
        "negative_random_noise": noise,
        "negative_gradient": gradient,
        "negative_checkerboard": checker,
        "negative_blank": np.zeros(shape, dtype=np.uint8),
    }


TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "rotation_4deg": rotate,
    "brightness_contrast": adjust_brightness_contrast,
    "mild_perspective": perspective_warp,
    "mild_gaussian_blur": gaussian_blur,
}


def evaluate(
    catalog_path: Path,
    image_directory: Path,
    output_directory: Path,
) -> dict:
    database = ExhibitDatabase.load(catalog_path, image_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    query_directory = output_directory / "synthetic_queries"
    query_directory.mkdir(parents=True, exist_ok=True)

    results = []
    per_transform: dict[str, list[dict]] = defaultdict(list)

    for metadata in database.list_exhibits():
        exhibit_id = metadata["id"]
        record = database.get(exhibit_id)
        reference = record["image"]

        for transform_name, transform in TRANSFORMS.items():
            query = transform(reference)
            query_name = f"{exhibit_id}__{transform_name}.png"
            query_path = query_directory / query_name
            if not cv2.imwrite(str(query_path), query):
                raise IOError(f"Could not save synthetic query: {query_path}")

            prediction = database.recognize(query)
            predicted_metadata = prediction.get("exhibit") or {}
            predicted_id = predicted_metadata.get("id")
            recognized = bool(prediction.get("recognized"))
            correct = recognized and predicted_id == exhibit_id
            wrong = recognized and predicted_id != exhibit_id

            case = {
                "expected_id": exhibit_id,
                "expected_name": metadata["name"],
                "transform": transform_name,
                "query_image": str(query_path.relative_to(PROJECT_ROOT)),
                "recognized": recognized,
                "predicted_id": predicted_id,
                "correct": correct,
                "wrong_identification": wrong,
                "missed": not recognized,
                "good_matches": int(prediction.get("good_matches", 0)),
                "inliers": int(prediction.get("inliers", 0)),
                "inlier_ratio": float(prediction.get("inlier_ratio", 0.0)),
                "reason": prediction.get("reason"),
            }
            results.append(case)
            per_transform[transform_name].append(case)

    # Out-of-catalog controls: deliberately non-exhibit images.
    first_reference = next(iter(database._exhibits.values()))["image"]
    negative_directory = output_directory / "negative_queries"
    negative_directory.mkdir(parents=True, exist_ok=True)
    negative_results = []

    for negative_name, query in build_negative_queries(first_reference.shape).items():
        query_path = negative_directory / f"{negative_name}.png"
        if not cv2.imwrite(str(query_path), query):
            raise IOError(f"Could not save negative query: {query_path}")
        prediction = database.recognize(query)
        predicted_metadata = prediction.get("exhibit") or {}
        recognized = bool(prediction.get("recognized"))
        negative_results.append({
            "query_type": negative_name,
            "query_image": str(query_path.relative_to(PROJECT_ROOT)),
            "rejected": not recognized,
            "false_positive": recognized,
            "predicted_id": predicted_metadata.get("id"),
            "good_matches": int(prediction.get("good_matches", 0)),
            "inliers": int(prediction.get("inliers", 0)),
            "inlier_ratio": float(prediction.get("inlier_ratio", 0.0)),
            "reason": prediction.get("reason"),
        })

    total = len(results)
    correct_count = sum(item["correct"] for item in results)
    wrong_count = sum(item["wrong_identification"] for item in results)
    missed_count = sum(item["missed"] for item in results)
    negative_count = len(negative_results)
    rejected_count = sum(item["rejected"] for item in negative_results)
    false_positive_count = sum(item["false_positive"] for item in negative_results)

    transform_summary = {}
    for name, cases in per_transform.items():
        count = len(cases)
        transform_summary[name] = {
            "queries": count,
            "correct": sum(item["correct"] for item in cases),
            "wrong_identifications": sum(item["wrong_identification"] for item in cases),
            "missed": sum(item["missed"] for item in cases),
            "accuracy": sum(item["correct"] for item in cases) / count if count else 0.0,
        }

    report = {
        "evaluation_type": "controlled_synthetic_robustness_test",
        "warning": (
            "Queries are transformed copies of catalog reference images. "
            "These results do not measure recognition accuracy on independent "
            "museum photographs or real-world visitor captures."
        ),
        "catalog": str(catalog_path),
        "reference_count": len(database),
        "transformations": list(TRANSFORMS),
        "total_queries": total,
        "correct_identifications": correct_count,
        "wrong_identifications": wrong_count,
        "missed_recognitions": missed_count,
        "accuracy": correct_count / total if total else 0.0,
        "negative_control_count": negative_count,
        "negative_controls_rejected": rejected_count,
        "negative_control_false_positives": false_positive_count,
        "negative_control_rejection_rate": (
            rejected_count / negative_count if negative_count else 0.0
        ),
        "transform_summary": transform_summary,
        "cases": results,
        "negative_controls": negative_results,
    }

    report_path = output_directory / "museum_synthetic_robustness_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = __import__("argparse").ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "museum_exhibits.json",
    )
    parser.add_argument(
        "--image-directory",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "exhibit_images",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "museum_robustness",
    )
    args = parser.parse_args()

    report = evaluate(args.catalog, args.image_directory, args.output_directory)
    print("\n===== SYNTHETIC MUSEUM ROBUSTNESS RESULTS =====")
    print(f"References: {report['reference_count']}")
    print(f"Queries: {report['total_queries']}")
    print(f"Correct: {report['correct_identifications']}")
    print(f"Wrong identifications: {report['wrong_identifications']}")
    print(f"Missed: {report['missed_recognitions']}")
    print(f"Positive-query accuracy: {report['accuracy']:.2%}")
    print(
        f"Negative controls rejected: {report['negative_controls_rejected']}/"
        f"{report['negative_control_count']} "
        f"({report['negative_control_rejection_rate']:.2%})"
    )
    print(f"Negative-control false positives: {report['negative_control_false_positives']}")
    print("\nBy transformation:")
    for name, summary in report["transform_summary"].items():
        print(
            f"  {name}: {summary['correct']}/{summary['queries']} correct "
            f"({summary['accuracy']:.2%}); "
            f"{summary['wrong_identifications']} wrong; {summary['missed']} missed"
        )
    print(f"\nFull report: {args.output_directory / 'museum_synthetic_robustness_report.json'}")
    print(f"Query images: {args.output_directory / 'synthetic_queries'}")


if __name__ == "__main__":
    main()
