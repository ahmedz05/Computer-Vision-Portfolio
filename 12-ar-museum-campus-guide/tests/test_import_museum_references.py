import json

import cv2
import numpy as np

from src.import_museum_references import import_references
from src.exhibit_database import ExhibitDatabase


def test_import_cc0_manifest_builds_loadable_catalog(tmp_path):
    project_root = tmp_path / "project"
    image_path = project_root / "data" / "museum_reference" / "images" / "sample.jpg"
    image_path.parent.mkdir(parents=True)

    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(320, 320, 3), dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)

    manifest = [{
        "id": 123,
        "accession_number": "A-123",
        "title": "Sample Egyptian artifact",
        "culture": "Egyptian",
        "license": "CC0",
        "source_record": "https://example.org/record/123",
        "local_file": "data/museum_reference/images/sample.jpg",
    }]
    metadata_path = project_root / "data" / "museum_reference" / "metadata.json"
    metadata_path.write_text(json.dumps(manifest), encoding="utf-8")

    catalog_path = project_root / "outputs" / "museum_exhibits.json"
    database, report = import_references(
        metadata_path=metadata_path,
        project_root=project_root,
        catalog_path=catalog_path,
    )

    assert len(database) == 1
    assert report["imported_count"] == 1
    assert report["skipped_count"] == 0
    assert catalog_path.is_file()
    assert (catalog_path.parent / "museum_import_report.json").is_file()

    loaded = ExhibitDatabase.load(catalog_path)
    assert len(loaded) == 1
    assert "cleveland-123" in loaded
