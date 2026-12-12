import csv
import importlib.util
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = PROJECT_ROOT / "scripts" / "prepare_writer_splits.py"
SPEC = importlib.util.spec_from_file_location(
    "arabic_ocr_prepare_writer_splits", MODULE_PATH
)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Could not load Arabic OCR split utility: {MODULE_PATH}")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
create_writer_splits = MODULE.create_writer_splits


def _write_annotations(path: Path, writer_count: int = 10):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "text", "writer_id"])
        writer.writeheader()
        for writer_index in range(writer_count):
            for sample_index in range(2):
                writer.writerow({
                    "image_path": f"images/w{writer_index}_{sample_index}.png",
                    "text": "مرحبا",
                    "writer_id": f"writer_{writer_index}",
                })


def test_writer_splits_are_disjoint_and_complete(tmp_path):
    source = tmp_path / "annotations.csv"
    _write_annotations(source)
    output = tmp_path / "splits"
    card = create_writer_splits(source, output, seed=11)

    assert set(card["writer_counts"]) == {"train", "val", "test"}
    assert all(count > 0 for count in card["writer_counts"].values())
    train = set(card["writer_ids"]["train"])
    val = set(card["writer_ids"]["val"])
    test = set(card["writer_ids"]["test"])
    assert not train & val
    assert not train & test
    assert not val & test
    assert len(train | val | test) == 10


def test_writer_split_rejects_missing_writer_metadata(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text("image_path,text\na.png,مرحبا\n", encoding="utf-8")
    with pytest.raises(ValueError, match="writer_id"):
        create_writer_splits(source, tmp_path / "out")


def test_writer_split_requires_three_writers(tmp_path):
    source = tmp_path / "few.csv"
    _write_annotations(source, writer_count=2)
    with pytest.raises(ValueError, match="At least 3 distinct writers"):
        create_writer_splits(source, tmp_path / "out")
