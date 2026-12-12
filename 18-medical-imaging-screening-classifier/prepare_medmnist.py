"""Download a MedMNIST benchmark and export it to the Project 18 folder layout.

Example (run from the portfolio root):
    python .\18-medical-imaging-screening-classifier\prepare_medmnist.py --dataset pneumoniamnist --output .\18-medical-imaging-screening-classifier\data\medical_images

The benchmark's official train/val/test splits are preserved. This script does not
create a patient-level split; consult the dataset's source documentation and terms.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def export_split(dataset, split_name: str, class_names: dict[str, str], output_root: Path) -> int:
    """Export one MedMNIST split into class folders; return exported image count."""
    images = np.asarray(dataset.imgs)
    labels = np.asarray(dataset.labels).reshape(-1)

    if len(images) == 0 or len(images) != len(labels):
        raise ValueError(f"{split_name} split has inconsistent or empty images/labels.")

    exported = 0
    for index, (array, label) in enumerate(zip(images, labels)):
        key = str(int(label))
        if key not in class_names:
            raise ValueError(f"Unexpected label {key!r} in {split_name} split.")

        image = Image.fromarray(np.asarray(array).squeeze()).convert("RGB")
        destination = output_root / split_name / class_names[key] / f"{split_name}_{index:06d}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="PNG")
        exported += 1

    return exported


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a MedMNIST dataset and export train/val/test folders."
    )
    parser.add_argument(
        "--dataset",
        default="pneumoniamnist",
        choices=["pneumoniamnist"],
        help="MedMNIST dataset to download (default: pneumoniamnist).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("18-medical-imaging-screening-classifier/data/medical_images"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/medmnist"),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete the existing output directory before exporting.",
    )
    args = parser.parse_args()

    if args.output.exists():
        if not args.force:
            raise FileExistsError(
                f"Output already exists: {args.output}. Use --force to replace it."
            )
        shutil.rmtree(args.output)

    try:
        import medmnist
        from medmnist import INFO
    except ImportError as error:
        raise SystemExit(
            "MedMNIST is not installed. Run: python -m pip install medmnist"
        ) from error

    info = INFO[args.dataset]
    dataset_class = getattr(medmnist, info["python_class"])
    class_names = {
        str(label): name.lower().replace(" ", "_").replace("/", "_")
        for label, name in info["label"].items()
    }

    if len(class_names) < 2:
        raise ValueError("Selected dataset must contain at least two classes.")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    counts = {}

    for split_name in ("train", "val", "test"):
        dataset = dataset_class(
            split=split_name,
            root=str(args.cache_dir),
            download=True,
            as_rgb=True,
            size=224,
        )
        counts[split_name] = export_split(
            dataset=dataset,
            split_name=split_name,
            class_names=class_names,
            output_root=args.output,
        )

    card = {
        "dataset": args.dataset,
        "provider": "MedMNIST",
        "homepage": "https://medmnist.com/",
        "original_data_sources": info.get("url", []),
        "class_mapping": class_names,
        "split_counts": counts,
        "split_protocol": "Official MedMNIST train/val/test splits; no re-splitting performed.",
        "image_note": "This script requests the MedMNIST 224x224 variant. The benchmark images are preprocessed source images, not original-resolution clinical scans.",
        "license_note": "Review MedMNIST terms and the original source dataset terms before use or redistribution. Do not infer commercial redistribution rights from the package download.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "DATASET_CARD.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(card, indent=2, ensure_ascii=False))
    print("\nExport complete. This prepares a benchmark for software/pipeline evaluation; it does not establish clinical performance.")


if __name__ == "__main__":
    main()
