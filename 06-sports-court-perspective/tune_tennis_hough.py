"""Select Hough parameters on the video-disjoint validation split only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_tennis_court import evaluate


HOUGH_THRESHOLDS = (45, 80, 120)
MIN_LINE_LENGTHS = (35, 80, 120)
MAX_LINE_GAPS = (15, 30)


def tune(manifest: str | Path, root: str | Path) -> dict:
    trials = []
    for threshold in HOUGH_THRESHOLDS:
        for min_length in MIN_LINE_LENGTHS:
            for max_gap in MAX_LINE_GAPS:
                params = {
                    "canny_low": 50,
                    "canny_high": 150,
                    "hough_threshold": threshold,
                    "min_line_length": min_length,
                    "max_line_gap": max_gap,
                }
                report = evaluate(
                    manifest,
                    root,
                    output_path=None,
                    split="val",
                    detector_params=params,
                )
                metrics = report["aggregate"]
                trials.append({
                    "detector_params": params,
                    "validation_metrics": metrics,
                })

    best = max(
        trials,
        key=lambda trial: (
            trial["validation_metrics"]["line_support_f1"],
            trial["validation_metrics"]["ground_truth_line_recall"],
            trial["validation_metrics"]["predicted_line_precision"],
        ),
    )
    return {
        "dataset": "Tennis Court Keypoints Dataset",
        "selection_split": "val",
        "objective": "maximize mean line-support F1",
        "detector_params": best["detector_params"],
        "best_validation_metrics": best["validation_metrics"],
        "grid": {
            "hough_thresholds": list(HOUGH_THRESHOLDS),
            "min_line_lengths": list(MIN_LINE_LENGTHS),
            "max_line_gaps": list(MAX_LINE_GAPS),
        },
        "trials": trials,
        "test_split_used_for_tuning": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/tennis_hough_config.json"))
    args = parser.parse_args()
    report = tune(args.manifest, args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "detector_params": report["detector_params"],
        "best_validation_metrics": report["best_validation_metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
