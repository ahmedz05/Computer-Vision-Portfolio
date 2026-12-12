"""Benchmark Project 05 bubble scoring on the public Wild-OMR capture set.

The dataset authors' MIT-licensed pipeline is used for sheet localization and
rectification. Project 05's own Otsu + measure_bubble scorer then reads the
published template geometry. This isolates bubble scoring from localization;
the authors' complete reader is reported as a reference baseline.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
SRC_ROOT = PROJECT_ROOT / "src"
for path in (SRC_ROOT, REPOSITORY_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from omr_grader import detect_answers_from_template


FILL_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35)


def split_sheets(answer_keys: dict, seed: int = 42) -> dict[str, str]:
    """Stratify by clean/erase/faint scenario while keeping each sheet intact."""
    grouped = defaultdict(list)
    for sheet_id, payload in answer_keys.items():
        grouped[payload["scenario"]].append(sheet_id)

    split_map = {}
    rng = random.Random(seed)
    for sheet_ids in grouped.values():
        sheet_ids = sorted(sheet_ids)
        rng.shuffle(sheet_ids)
        count = len(sheet_ids)
        train_end = max(1, int(count * 0.70))
        val_end = max(train_end + 1, int(count * 0.85))
        val_end = min(val_end, count - 1)
        for index, sheet_id in enumerate(sheet_ids):
            split_map[sheet_id] = (
                "train" if index < train_end
                else "val" if index < val_end
                else "test"
            )
    if set(split_map.values()) != {"train", "val", "test"}:
        raise ValueError("Wild-OMR sheet split did not produce all three partitions")
    return split_map


def _decode_project_scores(scores: dict, threshold: float,
                           options: list[str]) -> dict[int, dict]:
    predictions = {}
    for question_index in range(1, len(scores) + 1):
        question_scores = scores[question_index]
        selected = [
            option for option in options
            if question_scores[option] >= threshold
        ]
        if not selected:
            choice, status = None, "BLANK"
        elif len(selected) > 1:
            choice, status = selected, "MULTI"
        else:
            choice, status = selected[0], "OK"
        predictions[question_index] = {
            "choice": choice,
            "status": status,
        }
    return predictions


def _blank_predictions(question_count: int) -> dict[int, dict]:
    return {
        index: {"choice": None, "status": "BLANK"}
        for index in range(1, question_count + 1)
    }


def _metrics(samples: list[dict], method: str, split: str) -> dict:
    selected = [sample for sample in samples if sample["split"] == split]
    total = correct = auto_total = auto_correct = blank = multi = 0
    exact_images = 0
    erase_total = decoy_picks = 0
    per_condition = defaultdict(lambda: {"correct": 0, "total": 0, "images": 0})
    per_scenario = defaultdict(lambda: {"correct": 0, "total": 0, "images": 0})
    per_lighting = defaultdict(lambda: {"correct": 0, "total": 0, "images": 0})
    per_surface = defaultdict(lambda: {"correct": 0, "total": 0, "images": 0})
    per_device = defaultdict(lambda: {"correct": 0, "total": 0, "images": 0})

    for sample in selected:
        predictions = (
            sample["reference_predictions"]
            if method == "reference"
            else sample["project_predictions"]
        )
        image_correct = 0
        groups = (
            (per_condition, sample["condition"]),
            (per_scenario, sample["scenario"]),
            (per_lighting, sample["lighting"]),
            (per_surface, sample["surface"]),
            (per_device, sample["device"]),
        )
        for group, key in groups:
            group[key]["images"] += 1

        for index, expected in enumerate(sample["ground_truth"]):
            prediction = predictions[index + 1]
            choice = prediction["choice"]
            status = prediction["status"]
            is_correct = choice == expected
            total += 1
            correct += int(is_correct)
            image_correct += int(is_correct)
            blank += int(status == "BLANK")
            multi += int(status == "MULTI")
            if status == "OK":
                auto_total += 1
                auto_correct += int(is_correct)

            note = sample["notes"].get(str(index), {})
            if note.get("type") == "erase":
                erase_total += 1
                decoy_picks += int(
                    choice is not None and choice == note.get("decoy")
                )

            for group, key in groups:
                group[key]["correct"] += int(is_correct)
                group[key]["total"] += 1

        exact_images += int(image_correct == len(sample["ground_truth"]))

    def finalize(groups):
        return {
            key: {
                "images": value["images"],
                "questions": value["total"],
                "accuracy": value["correct"] / max(value["total"], 1),
            }
            for key, value in sorted(groups.items())
        }

    return {
        "split": split,
        "images": len(selected),
        "questions": total,
        "correct": correct,
        "question_accuracy": correct / max(total, 1),
        "exact_image_accuracy": exact_images / max(len(selected), 1),
        "exact_images": exact_images,
        "blank_questions": blank,
        "multi_questions": multi,
        "referral_rate": (blank + multi) / max(total, 1),
        "auto_questions": auto_total,
        "auto_accuracy": auto_correct / max(auto_total, 1),
        "erase_questions": erase_total,
        "erase_decoy_pick_rate": decoy_picks / max(erase_total, 1),
        "by_condition": finalize(per_condition),
        "by_scenario": finalize(per_scenario),
        "by_lighting": finalize(per_lighting),
        "by_surface": finalize(per_surface),
        "by_device": finalize(per_device),
    }


def _load_reference_pipeline(dataset_root: Path):
    code_dir = dataset_root / "code"
    if not code_dir.is_dir():
        raise FileNotFoundError(f"Wild-OMR reference code folder missing: {code_dir}")
    sys.path.insert(0, str(code_dir))
    sys.modules.pop("pipeline", None)
    return importlib.import_module("pipeline")


def _read_and_rectify(image_path: Path, pipeline):
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not decode Wild-OMR image: {image_path}")

    target = 1800
    scale = target / max(gray.shape)
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    homography, qr_sheet_id = pipeline.locate_sheet(gray, grid_refine=True)
    if homography is None:
        return None, qr_sheet_id

    maps = pipeline.dewarp_map(gray, homography)
    rectified = pipeline.rectify_full(gray, homography, maps)
    if rectified is None or rectified.size == 0:
        return None, qr_sheet_id
    return rectified, qr_sheet_id


def _reference_predictions(rectified: np.ndarray, pipeline) -> dict[int, dict]:
    centers = pipeline.snap_centers(rectified)
    predictions = {}
    for question_index in range(pipeline.GEOM["n_questions"]):
        question_key = f"q{question_index + 1}"
        scores = {
            option: pipeline.ink_score(
                rectified,
                *pipeline.GEOM["bubbles"][question_key][option],
                centre=centers.get((question_index, option)),
            )
            for option in pipeline.GEOM["options"]
        }
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        first_option, first_score = ranked[0]
        second_score = ranked[1][1]
        if first_score < pipeline.ABS_INK:
            choice, status = None, "BLANK"
        elif second_score / max(first_score, 1e-6) > pipeline.MULTI_RATIO:
            choice, status = first_option, "MULTI"
        else:
            choice, status = first_option, "OK"
        predictions[question_index + 1] = {
            "choice": choice,
            "status": status,
            "confidence": float(
                np.clip((first_score - second_score) / max(first_score, 1e-6), 0, 1)
            ) if first_score >= pipeline.ABS_INK else 0.0,
        }
    return predictions


def evaluate(dataset_root: str | Path, output_path: str | Path,
             manifest_path: str | Path, seed: int = 42) -> dict:
    dataset_root = Path(dataset_root).resolve()
    metadata_path = dataset_root / "metadata.csv"
    geometry_path = dataset_root / "protocol" / "template_geometry.json"
    answer_path = dataset_root / "protocol" / "answer_keys.json"
    for required in (metadata_path, geometry_path, answer_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        metadata = list(csv.DictReader(handle))
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    answer_keys = json.loads(answer_path.read_text(encoding="utf-8"))
    split_map = split_sheets(answer_keys, seed)
    pipeline = _load_reference_pipeline(dataset_root)

    samples = []
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as manifest_handle:
        for row in sorted(metadata, key=lambda item: item["filename"]):
            sheet_id = row["sheet_id"]
            if sheet_id not in answer_keys:
                continue
            split = split_map[sheet_id]
            answer_record = answer_keys[sheet_id]
            ground_truth = answer_record["gt"]
            if len(ground_truth) != geometry["n_questions"]:
                raise ValueError(f"Answer-key length mismatch for {sheet_id}")
            image_path = dataset_root / "images" / row["filename"]
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            record = {
                "filename": row["filename"],
                "image_path": f"images/{row['filename']}",
                "sheet_id": sheet_id,
                "split": split,
                "scenario": answer_record["scenario"],
                "condition": row["condition"],
                "device": row["device"],
                "lighting": row["lighting"],
                "tilt_deg": row["tilt_deg"],
                "surface": row["surface"],
                "ground_truth": ground_truth,
                "notes": answer_record.get("notes", {}),
            }
            manifest_handle.write(json.dumps(record) + "\n")

            rectified, qr_sheet_id = _read_and_rectify(image_path, pipeline)
            if rectified is None:
                project_predictions = _blank_predictions(geometry["n_questions"])
                reference_predictions = _blank_predictions(geometry["n_questions"])
                project_scores = None
                localized = False
            else:
                localized = True
                rectified_bgr = cv2.cvtColor(rectified, cv2.COLOR_GRAY2BGR)
                detection = detect_answers_from_template(
                    rectified_bgr,
                    geometry,
                    frame_width_px=pipeline.FW,
                    frame_height_px=pipeline.FH,
                    margin_px=pipeline.MARGIN,
                    scale_px_per_mm=pipeline.SCALE,
                    fill_threshold=0.20,
                )
                project_scores = {
                    question: values["scores"]
                    for question, values in detection["measurements"].items()
                }
                project_predictions = _decode_project_scores(
                    project_scores, 0.20, geometry["options"]
                )
                reference_predictions = _reference_predictions(rectified, pipeline)

            samples.append({
                **record,
                "project_scores": project_scores,
                "project_predictions": project_predictions,
                "reference_predictions": reference_predictions,
                "localized": localized,
                "qr_sheet_id": qr_sheet_id,
                "qr_id_match": bool(qr_sheet_id and qr_sheet_id == sheet_id),
            })

    val_tuning = []
    for threshold in FILL_THRESHOLDS:
        for sample in samples:
            if sample["project_scores"] is None:
                sample["project_predictions"] = _blank_predictions(
                    geometry["n_questions"]
                )
            else:
                sample["project_predictions"] = _decode_project_scores(
                    sample["project_scores"], threshold, geometry["options"]
                )
        metrics = _metrics(samples, "project", "val")
        val_tuning.append({
            "fill_threshold": threshold,
            "question_accuracy": metrics["question_accuracy"],
            "exact_image_accuracy": metrics["exact_image_accuracy"],
            "referral_rate": metrics["referral_rate"],
        })

    best_threshold = max(
        val_tuning,
        key=lambda item: (
            item["question_accuracy"],
            item["exact_image_accuracy"],
            -item["referral_rate"],
        ),
    )["fill_threshold"]

    for sample in samples:
        if sample["project_scores"] is None:
            sample["project_predictions"] = _blank_predictions(
                geometry["n_questions"]
            )
        else:
            sample["project_predictions"] = _decode_project_scores(
                sample["project_scores"], best_threshold, geometry["options"]
            )

    project_val = _metrics(samples, "project", "val")
    project_test = _metrics(samples, "project", "test")
    reference_val = _metrics(samples, "reference", "val")
    reference_test = _metrics(samples, "reference", "test")

    def localization_metrics(split):
        selected = [sample for sample in samples if sample["split"] == split]
        localized = sum(sample["localized"] for sample in selected)
        qr_matches = sum(sample["qr_id_match"] for sample in selected)
        return {
            "images": len(selected),
            "localized": localized,
            "localization_success_rate": localized / max(len(selected), 1),
            "qr_id_matches": qr_matches,
            "qr_id_match_rate": qr_matches / max(localized, 1),
        }

    dataset_card = {
        "dataset": "Wild-OMR",
        "source": "https://zenodo.org/records/21710005",
        "citation": (
            "Kutlu Z., Agca R. K., Emiroglu B. G., Akgul Y. "
            "Wild-OMR: A Public Phone-Camera Benchmark for Optical Mark "
            "Recognition Under Controlled Capture Variation."
        ),
        "data_license": "CC BY 4.0",
        "reference_code_license": "MIT",
        "image_count": len(metadata),
        "sheet_count": len(answer_keys),
        "questions_per_sheet": geometry["n_questions"],
        "options": geometry["options"],
        "split_unit": "sheet_id, stratified by clean/erase/faint scenario",
        "split_sheet_counts": {
            split: sum(value == split for value in split_map.values())
            for split in ("train", "val", "test")
        },
        "privacy": "Dataset authors state that all answer keys are synthetic and no personal data exists.",
        "method_scope": (
            "The Project 05 scorer is evaluated on images rectified by the "
            "dataset authors' MIT-licensed localization pipeline. The authors' "
            "complete reader is also reported as a reference baseline."
        ),
        "limitations": [
            "This isolates bubble scoring from the Project 05 sheet-localization stage.",
            "The dataset uses a single A4 form layout and does not establish performance on arbitrary OMR templates.",
            "The one-factor-at-a-time capture design does not estimate interactions between lighting and geometry.",
        ],
    }

    report = {
        "dataset": dataset_card,
        "project05": {
            "method": "Otsu binary threshold + Project 05 measure_bubble on reference-rectified sheets",
            "validation_threshold_sweep": val_tuning,
            "selected_fill_threshold": best_threshold,
            "validation": project_val,
            "test": project_test,
        },
        "dataset_reference_pipeline": {
            "method": "Wild-OMR authors' grid-refined, dewarped, per-bubble-snapped classical reader",
            "validation": reference_val,
            "test": reference_test,
        },
        "localization": {
            "validation": localization_metrics("val"),
            "test": localization_metrics("test"),
        },
        "per_image": [
            {
                "filename": sample["filename"],
                "sheet_id": sample["sheet_id"],
                "split": sample["split"],
                "condition": sample["condition"],
                "scenario": sample["scenario"],
                "localized": sample["localized"],
                "qr_id_match": sample["qr_id_match"],
                "project_question_accuracy": sum(
                    sample["project_predictions"][index + 1]["choice"] == expected
                    for index, expected in enumerate(sample["ground_truth"])
                ) / len(sample["ground_truth"]),
                "reference_question_accuracy": sum(
                    sample["reference_predictions"][index + 1]["choice"] == expected
                    for index, expected in enumerate(sample["ground_truth"])
                ) / len(sample["ground_truth"]),
            }
            for sample in samples
        ],
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    card_path = output_path.with_name("WILD_OMR_DATASET_CARD.json")
    card_path.write_text(json.dumps(dataset_card, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/wild_omr_evaluation.json"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/wild_omr_manifest.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = evaluate(args.dataset_root, args.output, args.manifest, args.seed)
    print(json.dumps({
        "selected_fill_threshold": report["project05"]["selected_fill_threshold"],
        "project05_test": report["project05"]["test"],
        "reference_test": report["dataset_reference_pipeline"]["test"],
        "test_localization": report["localization"]["test"],
    }, indent=2))


if __name__ == "__main__":
    main()
