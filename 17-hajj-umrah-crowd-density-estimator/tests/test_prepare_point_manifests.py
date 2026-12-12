import csv
import json
from pathlib import Path

import pytest

from prepare_point_manifests import prepare_point_manifests


def _csv(path: Path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "image_path", "width", "height", "split", "point_x", "point_y"
        ])
        writer.writeheader()
        writer.writerows([
            {"image_path": "train.jpg", "width": 100, "height": 80, "split": "train", "point_x": 10, "point_y": 20},
            {"image_path": "train.jpg", "width": 100, "height": 80, "split": "train", "point_x": 30, "point_y": 40},
            {"image_path": "val.jpg", "width": 100, "height": 80, "split": "val", "point_x": "", "point_y": ""},
            {"image_path": "test.jpg", "width": 100, "height": 80, "split": "test", "point_x": 50, "point_y": 60},
        ])


def test_point_manifest_groups_points_by_image_and_preserves_splits(tmp_path):
    source = tmp_path / "points.csv"
    _csv(source)
    output = tmp_path / "out"
    card = prepare_point_manifests(source, output)
    assert card["head_counts"] == {"train": 2, "val": 0, "test": 1}
    val = json.loads((output / "val.jsonl").read_text(encoding="utf-8"))
    assert val["points"] == []


def test_point_manifest_rejects_out_of_bounds_coordinates(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text(
        "image_path,width,height,split,point_x,point_y\n"
        "a.jpg,10,10,train,11,5\n"
        "b.jpg,10,10,val,1,1\n"
        "c.jpg,10,10,test,1,1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="outside image bounds"):
        prepare_point_manifests(source, tmp_path / "out")
