"""Tune pixel-difference thresholds on PKLot validation dates only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_pklot import evaluate_records, load_records


PIXEL_THRESHOLDS = (15, 20, 25, 30, 35)
OCCUPANCY_THRESHOLDS = (0.06, 0.08, 0.10, 0.12, 0.15)


def tune(records: list[dict], dataset_root: str | Path) -> dict:
    results = []
    for pixel_threshold in PIXEL_THRESHOLDS:
        for occupancy_threshold in OCCUPANCY_THRESHOLDS:
            report = evaluate_records(
                records,
                dataset_root,
                pixel_threshold=pixel_threshold,
                occupancy_threshold=occupancy_threshold,
                evaluation_split="validation",
            )
            metrics = report["overall"]
            score = (
                0.5 * metrics["f1_occupied"]
                + 0.5 * metrics["balanced_accuracy"]
            )
            results.append({
                "pixel_threshold": pixel_threshold,
                "occupancy_threshold": occupancy_threshold,
                "score": score,
                "validation_metrics": metrics,
            })

    best = max(
        results,
        key=lambda item: (
            item["score"],
            item["validation_metrics"]["f1_occupied"],
            item["validation_metrics"]["specificity_empty"],
        ),
    )
    return {
        "dataset": "PKLot",
        "selection_split": "validation",
        "objective": "0.5 * occupied F1 + 0.5 * balanced accuracy",
        "pixel_threshold": best["pixel_threshold"],
        "occupancy_threshold": best["occupancy_threshold"],
        "best_validation_score": best["score"],
        "best_validation_metrics": best["validation_metrics"],
        "grid": {
            "pixel_thresholds": list(PIXEL_THRESHOLDS),
            "occupancy_thresholds": list(OCCUPANCY_THRESHOLDS),
        },
        "all_trials": results,
        "test_split_used_for_tuning": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/pklot_tuned_thresholds.json"))
    args = parser.parse_args()

    report = tune(load_records(args.manifest), args.dataset_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "pixel_threshold": report["pixel_threshold"],
        "occupancy_threshold": report["occupancy_threshold"],
        "best_validation_score": report["best_validation_score"],
        "best_validation_metrics": report["best_validation_metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
