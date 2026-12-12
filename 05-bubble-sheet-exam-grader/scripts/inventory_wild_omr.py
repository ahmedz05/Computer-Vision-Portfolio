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

    metadata_path = root / "wild-omr-release" / "metadata.csv"
    metadata_rows = []
    metadata_counts = {}
    if metadata_path.is_file():
        with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
            metadata_rows = list(csv.DictReader(handle))
        for field in ("sheet_id", "device", "condition", "lighting", "tilt_deg", "surface"):
            metadata_counts[field] = dict(Counter(
                row.get(field, "") for row in metadata_rows
            ))

    protocol_root = root / "wild-omr-release" / "protocol"
    geometry_path = protocol_root / "template_geometry.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8")) if geometry_path.is_file() else {}
    answer_path = protocol_root / "answer_keys.json"
    answer_keys = json.loads(answer_path.read_text(encoding="utf-8")) if answer_path.is_file() else {}

    license_text = {}
    for license_name in ("LICENSE-DATA", "LICENSE-CODE"):
        license_path = root / "wild-omr-release" / license_name
        if license_path.is_file():
            license_text[license_name] = license_path.read_text(encoding="utf-8")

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
        "metadata_row_count": len(metadata_rows),
        "metadata_counts": metadata_counts,
        "metadata_sample": metadata_rows[:5],
        "template_geometry": {
            key: geometry.get(key)
            for key in (
                "page", "n_questions", "options", "bubble_d_mm",
                "bubble_d_norm_w", "bubble_d_norm_h", "fiducials_mm",
                "frame_w_mm", "frame_h_mm",
            )
        },
        "template_bubble_count": len(geometry.get("bubbles", {})),
        "template_bubble_sample": dict(
            list(geometry.get("bubbles", {}).items())[:5]
        ),
        "answer_key_sheet_count": len(answer_keys),
        "answer_key_sample": dict(list(answer_keys.items())[:3]),
        "license_text": license_text,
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
