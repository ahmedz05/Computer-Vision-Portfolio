"""Evaluate the PKLot empty-reference baseline on validation or test dates.

The reference is built exclusively from vacant crops in training dates. Threshold
selection may use validation dates; final test metrics are reported separately.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
for import_root in (PROJECT_ROOT, REPOSITORY_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from src.parking_counter import analyze_parking


def load_records(manifest_path: str | Path) -> list[dict]:
    records = []
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on manifest line {line_number}") from error
    if not records:
        raise ValueError("PKLot manifest is empty")
    return records


def _read_image(dataset_root: Path, relative_path: str) -> np.ndarray:
    image_path = dataset_root / relative_path
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read dataset image: {image_path}")
    return image


def build_empty_reference(
    train_records: list[dict],
    dataset_root: Path,
    *,
    return_selected: bool = False,
):
    """Compose one empty reference from vacant training-date crops only."""
    if not train_records:
        raise ValueError("At least one training record is required")

    first_image = _read_image(dataset_root, train_records[0]["image"])
    reference = first_image.copy()
    height, width = reference.shape[:2]
    selected_spaces = set()

    for record in train_records:
        source = _read_image(dataset_root, record["image"])
        if source.shape[:2] != (height, width):
            raise ValueError("All images in one camera split must have matching dimensions")

        for space in record["spaces"]:
            space_id = str(space["id"])
            if space_id in selected_spaces or space["occupied"] != 0:
                continue

            polygon = np.asarray(space["polygon"], dtype=np.float32)
            if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
                raise ValueError(f"Invalid polygon for parking space {space_id}")
            if (
                not np.isfinite(polygon).all()
                or np.any(polygon[:, 0] < 0)
                or np.any(polygon[:, 0] >= width)
                or np.any(polygon[:, 1] < 0)
                or np.any(polygon[:, 1] >= height)
            ):
                raise ValueError(f"Out-of-bounds polygon for parking space {space_id}")

            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)
            cv2.copyTo(source, mask, reference)
            selected_spaces.add(space_id)

    if return_selected:
        return reference, selected_spaces
    return reference


def _metrics(labels: list[int], predictions: list[int]) -> dict:
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    total = tp + tn + fp + fn
    return {
        "samples": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision_occupied": precision,
        "recall_occupied": recall,
        "specificity_empty": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1_occupied": f1,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def evaluate_records(
    records: list[dict],
    dataset_root: str | Path,
    pixel_threshold: int = 25,
    occupancy_threshold: float = 0.12,
    evaluation_split: str = "test",
) -> dict:
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("evaluation_split must be 'validation' or 'test'")
    dataset_root = Path(dataset_root).resolve()

    by_lot = defaultdict(list)
    for record in records:
        by_lot[str(record["lot_id"])].append(record)

    all_labels, all_predictions = [], []
    lot_reports = {}
    excluded_spaces = 0

    for lot_id, lot_records in sorted(by_lot.items()):
        train_records = [record for record in lot_records if record["split"] == "train"]
        evaluation_records = [
            record for record in lot_records if record["split"] == evaluation_split
        ]
        if not train_records or not evaluation_records:
            continue

        reference, reference_space_ids = build_empty_reference(
            train_records, dataset_root, return_selected=True
        )
        labels, predictions = [], []

        for record in evaluation_records:
            current = _read_image(dataset_root, record["image"])
            eligible_truth = [
                space for space in record["spaces"]
                if str(space["id"]) in reference_space_ids
                and space["occupied"] is not None
            ]
            excluded_spaces += len(record["spaces"]) - len(eligible_truth)
            if not eligible_truth:
                continue

            spaces = [
                {"id": str(space["id"]), "polygon": space["polygon"]}
                for space in eligible_truth
            ]
            result = analyze_parking(
                current,
                reference,
                spaces,
                pixel_threshold=pixel_threshold,
                occupancy_threshold=occupancy_threshold,
            )
            truth_by_id = {
                str(space["id"]): int(space["occupied"])
                for space in eligible_truth
            }
            prediction_by_id = {
                str(space["id"]): int(space["status"] == "occupied")
                for space in result["spaces"]
            }
            for space_id, truth in truth_by_id.items():
                if space_id not in prediction_by_id:
                    raise ValueError(f"Missing prediction for space {space_id}")
                labels.append(truth)
                predictions.append(prediction_by_id[space_id])

        if labels:
            lot_reports[lot_id] = _metrics(labels, predictions)
            all_labels.extend(labels)
            all_predictions.extend(predictions)

    if not all_labels:
        raise ValueError(
            f"No evaluable PKLot samples found for {evaluation_split}; "
            "check training references and date-level splits"
        )

    return {
        "dataset": "PKLot",
        "task": "binary parking-space occupancy classification",
        "evaluation_split": evaluation_split,
        "pixel_threshold": pixel_threshold,
        "occupancy_threshold": occupancy_threshold,
        "method": "existing empty-reference pixel-difference baseline",
        "reference_policy": (
            "per-camera composite assembled exclusively from vacant "
            "parking-space crops in training dates"
        ),
        "overall": _metrics(all_labels, all_predictions),
        "by_parking_lot": lot_reports,
        "excluded_space_observations_without_vacant_training_reference_or_known_label": excluded_spaces,
        "limitations": [
            "PKLot images are from Brazilian university parking lots, not Cairo.",
            "The reference is a composite of real vacant training crops, not a single captured empty-lot frame.",
            "Observations without a vacant training reference or known occupancy label are excluded and counted.",
            "Lighting and weather differences can cause false changes for this pixel-difference baseline.",
            "Date-level splitting reduces adjacent-frame leakage but does not test cross-camera generalization.",
            "These benchmark results do not establish deployment performance.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/pklot_evaluation.json"))
    parser.add_argument("--pixel-threshold", type=int, default=25)
    parser.add_argument("--occupancy-threshold", type=float, default=0.12)
    parser.add_argument("--evaluation-split", choices=("validation", "test"), default="test")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    pixel_threshold = args.pixel_threshold
    occupancy_threshold = args.occupancy_threshold
    if args.config is not None:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        pixel_threshold = int(config["pixel_threshold"])
        occupancy_threshold = float(config["occupancy_threshold"])

    report = evaluate_records(
        load_records(args.manifest),
        args.dataset_root,
        pixel_threshold=pixel_threshold,
        occupancy_threshold=occupancy_threshold,
        evaluation_split=args.evaluation_split,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    print(f"Evaluation report: {args.output}")


if __name__ == "__main__":
    main()
