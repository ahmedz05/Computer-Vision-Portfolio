from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

DEFAULT_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class ImageRecord:
    image_path: str
    class_name: str
    class_index: int
    split: str


def discover_classes(train_dir: str | Path) -> list[str]:
    train_dir = Path(train_dir)

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    classes = sorted(
        path.name for path in train_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )

    if len(classes) < 2:
        raise ValueError("At least two class directories are required.")

    return classes


def is_valid_image(image_path: str | Path) -> bool:
    image_path = Path(image_path)

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        return False

    try:
        with Image.open(image_path) as image:
            image.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def scan_split(
    split_dir: str | Path,
    class_to_index: dict[str, int],
    split_name: str,
    skip_corrupt: bool = True,
) -> list[ImageRecord]:
    split_dir = Path(split_dir)

    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split not found: {split_dir}")

    records = []

    for class_name, class_index in class_to_index.items():
        class_dir = split_dir / class_name

        if not class_dir.is_dir():
            raise ValueError(
                f"Missing class directory '{class_name}' in {split_dir}"
            )

        for image_path in sorted(class_dir.rglob("*")):
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            if not is_valid_image(image_path):
                if skip_corrupt:
                    continue
                raise ValueError(f"Invalid image: {image_path}")

            records.append(
                ImageRecord(
                    image_path=str(image_path.resolve()),
                    class_name=class_name,
                    class_index=class_index,
                    split=split_name,
                )
            )

    if not records:
        raise ValueError(f"No valid images found in {split_dir}")

    return records


def scan_dataset(
    dataset_root: str | Path,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    skip_corrupt: bool = True,
) -> dict:
    dataset_root = Path(dataset_root)

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    train_dir = dataset_root / "train"
    classes = discover_classes(train_dir)
    class_to_index = {
        class_name: index
        for index, class_name in enumerate(classes)
    }

    result = {
        "dataset_root": str(dataset_root.resolve()),
        "classes": classes,
        "class_to_index": class_to_index,
        "splits": {},
    }

    for split_name in splits:
        split_dir = dataset_root / split_name

        records = scan_split(
            split_dir=split_dir,
            class_to_index=class_to_index,
            split_name=split_name,
            skip_corrupt=skip_corrupt,
        )

        result["splits"][split_name] = records

    return result


def create_dataset_summary(dataset: dict) -> dict:
    summary = {
        "dataset_root": dataset["dataset_root"],
        "classes": dataset["classes"],
        "class_to_index": dataset["class_to_index"],
        "split_counts": {},
        "class_counts": {},
    }

    for split_name, records in dataset["splits"].items():
        summary["split_counts"][split_name] = len(records)
        summary["class_counts"][split_name] = {
            class_name: sum(
                record.class_name == class_name
                for record in records
            )
            for class_name in dataset["classes"]
        }

    return summary


def save_dataset_manifest(
    dataset: dict,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = {
        "dataset_root": dataset["dataset_root"],
        "classes": dataset["classes"],
        "class_to_index": dataset["class_to_index"],
        "splits": {
            split_name: [
                asdict(record) for record in records
            ]
            for split_name, records in dataset["splits"].items()
        },
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    return output_path