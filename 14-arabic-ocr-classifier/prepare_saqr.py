"""Acquire the public SAQR Egyptian Arabic handwriting dataset.

Only handwritten line images and transcriptions are exported. The provider's
writer-independent train/validation/test partitions are preserved. Demographic
category labels and pseudonymous writer identifiers are never written to disk;
writer identifiers are used in-memory only to verify split disjointness.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image

DATASET_ID = "mahmoudsalah01/SAQR"
DATASET_REVISION = "8a2c9585860a8b1161fe8abb64f2f0496e3ab6c9"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"


def prepare_dataset(dataset, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir).expanduser().resolve()
    image_root = output_dir / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    required_splits = ("train", "validation", "test")
    missing = set(required_splits) - set(dataset)
    if missing:
        raise ValueError(f"SAQR source is missing splits: {sorted(missing)}")

    required_columns = {"hw_image", "text", "student_id"}
    writer_sets: dict[str, set[str]] = {}
    split_counts = Counter()
    rows_by_split: dict[str, list[dict[str, str]]] = {}

    for split_name in required_splits:
        split = dataset[split_name]
        missing_columns = required_columns - set(split.column_names)
        if missing_columns:
            raise ValueError(
                f"{split_name} is missing columns: {sorted(missing_columns)}"
            )

        writer_ids = set()
        rows = []
        for index, sample in enumerate(split):
            writer_id = str(sample.get("student_id", "")).strip()
            if not writer_id:
                raise ValueError(f"Missing writer grouping metadata in {split_name} row {index}")
            writer_ids.add(writer_id)

            text = sample.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing transcription in {split_name} row {index}")

            image = sample.get("hw_image")
            if image is None or not hasattr(image, "convert"):
                raise ValueError(f"Missing handwritten image in {split_name} row {index}")

            relative_path = Path("images") / f"{split_name}_{index:05d}.png"
            image.convert("L").save(output_dir / relative_path, format="PNG")
            rows.append({
                "image_path": relative_path.as_posix(),
                "text": text.strip(),
            })
            split_counts[split_name] += 1

        if not rows:
            raise ValueError(f"{split_name} split is empty")
        writer_sets[split_name] = writer_ids
        rows_by_split[split_name] = rows

    for left_index, left in enumerate(required_splits):
        for right in required_splits[left_index + 1:]:
            overlap = writer_sets[left] & writer_sets[right]
            if overlap:
                raise ValueError(
                    f"Writer leakage between {left} and {right}: {len(overlap)} shared writers"
                )

    for split_name, rows in rows_by_split.items():
        csv_name = "val.csv" if split_name == "validation" else f"{split_name}.csv"
        with (output_dir / csv_name).open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_path", "text"])
            writer.writeheader()
            writer.writerows(rows)

    card = {
        "dataset": "SAQR — Paired Printed-Handwritten Arabic Line Dataset",
        "source": DATASET_URL,
        "revision": DATASET_REVISION,
        "license": "CC BY 4.0",
        "citation": (
            "Kasem et al. (2026), A Paired Printed-Handwritten Arabic Line Dataset "
            "for Handwriting Recognition and Cross-Modal Retrieval, Scientific Data, "
            "https://doi.org/10.1038/s41597-026-08545-w"
        ),
        "task": "Arabic handwritten line recognition (image-to-text)",
        "split_counts": dict(split_counts),
        "writer_counts_by_split": {
            name: len(writer_sets[name]) for name in required_splits
        },
        "writer_independent": True,
        "writer_overlap_counts": {
            "train_validation": len(writer_sets["train"] & writer_sets["validation"]),
            "train_test": len(writer_sets["train"] & writer_sets["test"]),
            "validation_test": len(writer_sets["validation"] & writer_sets["test"]),
        },
        "exported_fields": ["handwritten image", "Arabic transcription"],
        "omitted_fields": [
            "gender/category labels",
            "pseudonymous student identifiers",
            "printed reference images",
            "form creator metadata",
        ],
        "privacy_note": (
            "Student identifiers are used only in memory to verify writer-disjoint "
            "partitions and are not exported. Demographic labels are not used."
        ),
        "limitations": [
            "This is a modest 2,263-line benchmark; CER/WER confidence intervals may be wide.",
            "The benchmark uses formal Arabic prose and does not cover all dialects or handwriting domains.",
            "The dataset contains student handwriting; use only under its published terms and do not attempt re-identification.",
        ],
        "local_root": str(output_dir),
    }
    (output_dir / "DATASET_CARD.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return card


def download_and_prepare(output_dir: str | Path) -> dict:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit(
            "Install the acquisition dependency with: python -m pip install datasets"
        ) from error

    dataset = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    return prepare_dataset(dataset, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/saqr"),
    )
    args = parser.parse_args()
    card = download_and_prepare(args.output)
    print(json.dumps({
        "split_counts": card["split_counts"],
        "writer_counts_by_split": card["writer_counts_by_split"],
        "writer_independent": card["writer_independent"],
        "license": card["license"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
