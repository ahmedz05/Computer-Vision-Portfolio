"""Import the locally downloaded Cleveland Museum CC0 images into the exhibit catalog.

Run from the portfolio root:
    python .\\12-ar-museum-campus-guide\\src\\import_museum_references.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PORTFOLIO_ROOT = PROJECT_ROOT.parent
if str(PORTFOLIO_ROOT) not in sys.path:
    sys.path.insert(0, str(PORTFOLIO_ROOT))

from src.exhibit_database import ExhibitDatabase


def import_references(
    metadata_path: str | Path,
    project_root: str | Path = PROJECT_ROOT,
    catalog_path: str | Path | None = None,
) -> tuple[ExhibitDatabase, dict]:
    """Build an ORB-searchable catalog from the CC0 acquisition manifest."""
    metadata_path = Path(metadata_path)
    project_root = Path(project_root)
    catalog_path = Path(catalog_path) if catalog_path else (
        project_root / "outputs" / "museum_exhibits.json"
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Museum metadata manifest not found: {metadata_path}")

    records = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Museum metadata manifest must contain a JSON list.")

    database = ExhibitDatabase()
    imported, skipped = [], []

    for index, item in enumerate(records):
        if not isinstance(item, dict):
            skipped.append({"index": index, "reason": "record is not an object"})
            continue
        if item.get("license") != "CC0":
            skipped.append({"index": index, "reason": "record is not explicitly CC0"})
            continue

        relative_image = item.get("local_file")
        if not isinstance(relative_image, str) or not relative_image.strip():
            skipped.append({"index": index, "reason": "missing local_file"})
            continue

        image_path = (project_root / relative_image).resolve()
        try:
            image_path.relative_to(project_root.resolve())
        except ValueError:
            skipped.append({"index": index, "reason": "image path escapes project directory"})
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            skipped.append({"index": index, "reason": f"unreadable image: {relative_image}"})
            continue

        raw_id = item.get("id") or item.get("accession_number") or f"museum-{index}"
        exhibit_id = f"cleveland-{raw_id}"
        title = str(item.get("title") or f"Museum object {raw_id}").strip()
        culture = str(item.get("culture") or "Culture not recorded").strip()
        metadata = {
            "id": exhibit_id,
            "name": title,
            "description": f"{title}. Culture: {culture}. CC0 reference image from the Cleveland Museum of Art Open Access collection.",
            "location": "Cleveland Museum of Art, Cleveland, Ohio",
            "source": item.get("source_record"),
            "license": "CC0",
            "accession_number": item.get("accession_number"),
            "culture": culture,
        }

        try:
            database.add(image, metadata)
            imported.append({
                "id": exhibit_id,
                "title": title,
                "image": str(image_path),
                "keypoints": len(database.get(exhibit_id)["keypoints"]),
            })
        except ValueError as error:
            skipped.append({"index": index, "reason": str(error)})

    if len(database) == 0:
        raise RuntimeError(
            "No usable exhibit references were imported. Check image files and feature content."
        )

    database.save(catalog_path)
    report = {
        "source_manifest": str(metadata_path),
        "catalog": str(catalog_path),
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "imported": imported,
        "skipped": skipped,
        "validation_note": (
            "This builds a reference catalog only. Recognition accuracy must be tested "
            "with separately captured query photos of the same physical exhibits."
        ),
    }
    report_path = catalog_path.with_name("museum_import_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return database, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=PROJECT_ROOT / "data" / "museum_reference" / "metadata.json",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "museum_exhibits.json",
    )
    args = parser.parse_args()

    _, report = import_references(args.metadata, PROJECT_ROOT, args.catalog)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
