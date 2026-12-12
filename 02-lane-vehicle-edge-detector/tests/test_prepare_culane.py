import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prepare_culane import prepare_manifests


def _dataset(root: Path):
    (root / "list").mkdir(parents=True)
    for split in ("train", "val", "test"):
        image = root / "driver_01" / f"{split}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"image-fixture")
        image.with_suffix(".lines.txt").write_text("10 20 30 40 50 60\n", encoding="utf-8")
        (root / "list" / f"{split}.txt").write_text(f"/driver_01/{split}.jpg\n", encoding="utf-8")


def test_culane_preparation_preserves_official_splits(tmp_path):
    root = tmp_path / "culane"
    _dataset(root)
    output = tmp_path / "manifests"
    card = prepare_manifests(root, output)
    assert card["sample_counts"] == {"train": 1, "val": 1, "test": 1}
    for split in ("train", "val", "test"):
        record = json.loads((output / f"{split}.jsonl").read_text(encoding="utf-8"))
        assert record["split"] == split
        assert record["lane_count"] == 1
        assert record["lanes"][0] == [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]


def test_culane_rejects_malformed_annotation(tmp_path):
    root = tmp_path / "culane"
    _dataset(root)
    (root / "driver_01" / "train.lines.txt").write_text("10 20 30\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed lane coordinates"):
        prepare_manifests(root, tmp_path / "out")
