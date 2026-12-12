
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


class DatasetValidationError(ValueError):
    """Raised when a leaf-image dataset is invalid."""


def scan_dataset(
    dataset_dir: str | Path,
    verify_images: bool = True,
) -> list[dict[str, str]]:
    """
    Scan a class-folder dataset.

    Expected layout:
        dataset/
            Tomato___Early_blight/
                image_001.jpg
            Tomato___healthy/
                image_002.jpg
    """
    root = Path(dataset_dir).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        raise DatasetValidationError(
            f"Dataset directory does not exist: {root}"
        )

    class_dirs = sorted(
        path for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )

    if not class_dirs:
        raise DatasetValidationError(
            "Dataset contains no class directories."
        )

    samples: list[dict[str, str]] = []

    for class_dir in class_dirs:
        image_paths = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        if not image_paths:
            raise DatasetValidationError(
                f"Class '{class_dir.name}' contains no supported images."
            )

        for image_path in image_paths:
            if verify_images:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except Exception as exc:
                    raise DatasetValidationError(
                        f"Invalid image file: {image_path}"
                    ) from exc

            samples.append({
                "path": str(image_path.resolve()),
                "label": class_dir.name,
            })

    return samples


def _validate_ratios(
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> None:
    ratios = (train_ratio, validation_ratio, test_ratio)

    if any(
        not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in ratios
    ):
        raise DatasetValidationError(
            "All split ratios must be finite positive numbers."
        )

    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-8):
        raise DatasetValidationError(
            "Train, validation, and test ratios must sum to 1.0."
        )


def _allocate_split_counts(
    sample_count: int,
    ratios: tuple[float, float, float],
) -> tuple[int, int, int]:
    """Allocate samples while keeping at least one per split."""
    if sample_count < 3:
        raise DatasetValidationError(
            "Each class needs at least 3 images for train/validation/test."
        )

    raw_counts = [sample_count * ratio for ratio in ratios]
    counts = [max(1, math.floor(value)) for value in raw_counts]

    while sum(counts) > sample_count:
        candidates = [
            index for index, count in enumerate(counts)
            if count > 1
        ]
        index = max(candidates, key=lambda i: counts[i] - raw_counts[i])
        counts[index] -= 1

    while sum(counts) < sample_count:
        index = max(
            range(3),
            key=lambda i: raw_counts[i] - counts[i],
        )
        counts[index] += 1

    return counts[0], counts[1], counts[2]


def create_splits(
    samples: list[dict[str, str]],
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Create deterministic, class-stratified dataset splits."""
    _validate_ratios(
        train_ratio,
        validation_ratio,
        test_ratio,
    )

    if not samples:
        raise DatasetValidationError("Cannot split an empty dataset.")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_paths: set[str] = set()

    for sample in samples:
        if not isinstance(sample, dict):
            raise DatasetValidationError("Every sample must be a dictionary.")

        path = sample.get("path")
        label = sample.get("label")

        if not isinstance(path, str) or not path.strip():
            raise DatasetValidationError("Every sample needs a valid path.")

        if not isinstance(label, str) or not label.strip():
            raise DatasetValidationError("Every sample needs a valid label.")

        normalized_path = str(Path(path).expanduser().resolve())

        if normalized_path in seen_paths:
            raise DatasetValidationError(
                f"Duplicate image path detected: {normalized_path}"
            )

        seen_paths.add(normalized_path)
        grouped[label].append({
            "path": normalized_path,
            "label": label,
        })

    ratios = (train_ratio, validation_ratio, test_ratio)
    rng = random.Random(seed)

    result = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for label in sorted(grouped):
        class_samples = grouped[label]
        rng.shuffle(class_samples)

        train_count, validation_count, test_count = (
            _allocate_split_counts(len(class_samples), ratios)
        )

        train_end = train_count
        validation_end = train_end + validation_count

        result["train"].extend(class_samples[:train_end])
        result["validation"].extend(
            class_samples[train_end:validation_end]
        )
        result["test"].extend(class_samples[validation_end:])

        if len(class_samples[validation_end:]) != test_count:
            raise RuntimeError("Internal split allocation error.")

    for split_samples in result.values():
        split_samples.sort(key=lambda item: (item["label"], item["path"]))

    return result


def create_manifest(
    dataset_dir: str | Path,
    output_path: str | Path,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Scan, split, and save a portable JSON dataset manifest."""
    root = Path(dataset_dir).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()

    samples = scan_dataset(root)
    splits = create_splits(
        samples,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    classes = sorted({sample["label"] for sample in samples})
    class_to_idx = {
        label: index for index, label in enumerate(classes)
    }

    manifest_splits: dict[str, list[dict[str, Any]]] = {}

    for split_name, split_samples in splits.items():
        manifest_splits[split_name] = [
            {
                "path": Path(sample["path"]).relative_to(root).as_posix(),
                "label": sample["label"],
                "class_index": class_to_idx[sample["label"]],
            }
            for sample in split_samples
        ]

    class_counts = dict(Counter(sample["label"] for sample in samples))

    manifest = {
        "version": 1,
        "dataset_root": str(root),
        "seed": seed,
        "classes": classes,
        "class_to_idx": class_to_idx,
        "class_counts": class_counts,
        "split_counts": {
            name: len(items)
            for name, items in manifest_splits.items()
        },
        "splits": manifest_splits,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return manifest


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a saved dataset manifest."""
    path = Path(manifest_path).expanduser().resolve()

    if not path.exists() or not path.is_file():
        raise DatasetValidationError(
            f"Manifest file does not exist: {path}"
        )

    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DatasetValidationError(
            "Manifest is not valid JSON."
        ) from exc

    required = {
        "version",
        "dataset_root",
        "classes",
        "class_to_idx",
        "splits",
    }

    if not isinstance(manifest, dict) or not required.issubset(manifest):
        raise DatasetValidationError(
            "Manifest is missing required fields."
        )

    if manifest["version"] != 1:
        raise DatasetValidationError(
            "Unsupported manifest version."
        )

    if not isinstance(manifest["splits"], dict):
        raise DatasetValidationError(
            "Manifest splits must be a dictionary."
        )

    return manifest
