"""Inventory Wild-OMR files and annotation schemas without copying images.

This is an acquisition inspection step. It does not claim model evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


TEXT_SUFFIXES = {".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".toml"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def inventory(root: str | Path, output: str | Path) -> dict:
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    files = sorted(path for path in root.rglob("*") if path.is_file())
    extensions = Counter(path.suffix.lower() or "[no extension]" for path in files)
    annotations = []
    documentation = []

    for path in files:
        suffix = path.suffix.lower()
        relative = path.relative_to(root).as_posix()
        if suffix == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.reader(handle)
                header = next(reader, [])
            annotations.append({
                "path": relative,
                "kind": "csv",
                "columns": header,
                "size_bytes": path.stat().st_size,
            })
        elif suffix == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                keys = list(payload)[:50] if isinstance(payload, dict) else []
                annotations.append({
                    "path": relative,
                    "kind": "json",
                    "top_level_keys": keys,
                    "size_bytes": path.stat().st_size,
                })
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                annotations.append({
                    "path": relative,
                    "kind": "json",
                    "parse_error": True,
                    "size_bytes": path.stat().st_size,
                })
        elif suffix in {".md", ".txt", ".yaml", ".yml", ".toml"}:
            documentation.append({
                "path": relative,
                "size_bytes": path.stat().st_size,
            })

    report = {
        "dataset": "Wild-OMR",
        "source_url": "https://zenodo.org/records/21710005",
        "license": {
            "images_annotations_metadata_predictions": "CC BY 4.0",
            "code": "MIT",
        },
        "file_count": len(files),
        "image_file_count": sum(count for ext, count in extensions.items() if ext in IMAGE_SUFFIXES),
        "extension_counts": dict(extensions),
        "annotation_files": annotations,
        "documentation_files": documentation,
        "files": [
            {"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size}
            for path in files
        ],
        "next_step": (
            "Map the released answer key, sheet IDs, QR identifiers, capture condition, "
            "and four-corner/layout metadata to the existing Project 05 grader before "
            "running held-out per-question metrics."
        ),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/wild_omr_inventory.json"))
    args = parser.parse_args()
    report = inventory(args.root, args.output)
    print(json.dumps({
        "file_count": report["file_count"],
        "image_file_count": report["image_file_count"],
        "extension_counts": report["extension_counts"],
        "annotation_files": report["annotation_files"],
        "documentation_files": report["documentation_files"],
    }, indent=2))


if __name__ == "__main__":
    main()
