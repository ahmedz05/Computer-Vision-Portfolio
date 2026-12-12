"""Download PlantDoc and build a leakage-aware manifest for Project 13.

The curated Hugging Face mirror publishes 2,578 field-condition images and a
provider split column. The provider's test partition is preserved; validation
is stratified only from the provider's training partition.

Source mirror: https://huggingface.co/datasets/geraldmc/plantdoc-full
Revision: v0.1.0
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from PIL import Image
from sklearn.model_selection import train_test_split

DATASET_ID = "geraldmc/plantdoc-full"
DATASET_REVISION = "v0.1.0"


def build_manifest(samples: Iterable[dict], output_dir: str | Path,
                   validation_ratio: float = 0.15, seed: int = 42) -> dict:
    """Write source images and a Project 13 manifest preserving the test split."""
    if not 0 < validation_ratio < 0.5:
        raise ValueError("validation_ratio must be between 0 and 0.5")

    output_dir = Path(output_dir).expanduser().resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    records = []
    source_split_counts = Counter()
    for index, sample in enumerate(samples):
        label = str(sample.get("class_label", "")).strip()
        split = str(sample.get("split", "")).strip().lower()
        image = sample.get("image")
        if not label:
            raise ValueError(f"Missing class_label in sample {index}")
        if split not in {"train", "test"}:
            raise ValueError(
                f"Expected provider split 'train' or 'test', got {split!r}"
            )
        if image is None or not hasattr(image, "convert"):
            raise ValueError(f"Sample {index} does not contain a decoded image")

        destination = image_dir / f"plantdoc_{index:06d}.jpg"
        image.convert("RGB").save(destination, format="JPEG", quality=95)
        records.append({
            "path": destination.relative_to(output_dir).as_posix(),
            "label": label,
            "provider_split": split,
        })
        source_split_counts[split] += 1

    if not records or not source_split_counts["train"] or not source_split_counts["test"]:
        raise ValueError("PlantDoc must contain non-empty provider train and test partitions")

    classes = sorted({record["label"] for record in records})
    class_to_idx = {label: index for index, label in enumerate(classes)}
    train_records = [record for record in records if record["provider_split"] == "train"]
    test_records = [record for record in records if record["provider_split"] == "test"]

    train_labels = [record["label"] for record in train_records]
    counts = Counter(train_labels)
    if any(count < 2 for count in counts.values()):
        raise ValueError("Every training class needs at least two samples for validation splitting")

    train_part, validation_part = train_test_split(
        train_records,
        test_size=validation_ratio,
        random_state=seed,
        stratify=train_labels,
    )

    splits = {}
    for split_name, split_records in (
        ("train", train_part),
        ("validation", validation_part),
        ("test", test_records),
    ):
        splits[split_name] = [
            {
                "path": record["path"],
                "label": record["label"],
                "class_index": class_to_idx[record["label"]],
            }
            for record in split_records
        ]

    class_counts = {
        split_name: dict(Counter(record["label"] for record in split_records))
        for split_name, split_records in (
            ("train", train_part),
            ("validation", validation_part),
            ("test", test_records),
        )
    }
    manifest = {
        "version": 1,
        "dataset_root": str(output_dir),
        "seed": seed,
        "classes": classes,
        "class_to_idx": class_to_idx,
        "class_counts": dict(Counter(record["label"] for record in records)),
        "split_counts": {name: len(items) for name, items in splits.items()},
        "splits": splits,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    card = {
        "dataset": "PlantDoc",
        "provider": "geraldmc/plantdoc-full",
        "source_url": f"https://huggingface.co/datasets/{DATASET_ID}",
        "revision": DATASET_REVISION,
        "declared_license": "CC BY 4.0 (curated mirror dataset card)",
        "license_caveat": (
            "The source images were web-scraped. The mirror's license declaration "
            "does not independently resolve copyright status for every underlying image. "
            "Use for research evaluation only unless image-level rights are confirmed; "
            "do not redistribute the downloaded images."
        ),
        "citation": (
            "Singh et al., PlantDoc: A Dataset for Visual Plant Disease Detection, "
            "CoDS-COMAD 2020, DOI: 10.1145/3371158.3371196."
        ),
        "image_count": len(records),
        "class_count": len(classes),
        "provider_split_counts": dict(source_split_counts),
        "final_split_counts": manifest["split_counts"],
        "split_protocol": (
            "Preserve provider test partition; create validation from provider train "
            f"partition using stratified split (seed={seed}, ratio={validation_ratio})."
        ),
        "class_counts_by_split": class_counts,
        "domain_limitations": [
            "PlantDoc is a field-condition benchmark but is not Egypt-specific.",
            "It does not validate the project on Egyptian crops or local disease prevalence.",
            "The upstream class 'Tomato two spotted spider mites leaf' has only 2 training images and no provider test images.",
            "Web-scraped source images may have unresolved image-level rights.",
        ],
    }
    (output_dir / "DATASET_CARD.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"manifest": manifest, "dataset_card": card}


def download_and_prepare(output_dir: str | Path, validation_ratio: float = 0.15,
                         seed: int = 42) -> dict:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit(
            "Install the optional acquisition dependency with: "
            "python -m pip install datasets"
        ) from error

    dataset = load_dataset(
        DATASET_ID,
        revision=DATASET_REVISION,
        split="train",
    )
    required_columns = {"image", "class_label", "split"}
    missing = required_columns - set(dataset.column_names)
    if missing:
        raise ValueError(f"PlantDoc source is missing columns: {sorted(missing)}")
    return build_manifest(dataset, output_dir, validation_ratio, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("13-egyptian-crop-leaf-disease-classifier/data/plantdoc"),
    )
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = download_and_prepare(args.output, args.validation_ratio, args.seed)
    print(json.dumps({
        "dataset_card": result["dataset_card"],
        "manifest_path": str(args.output / "manifest.json"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
