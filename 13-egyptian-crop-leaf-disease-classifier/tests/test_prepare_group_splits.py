import csv
from pathlib import Path

import pytest

from prepare_group_splits import create_group_splits


def _annotations(path: Path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "label", "group_id"])
        writer.writeheader()
        for label in ("healthy", "blight"):
            for group in range(12):
                for frame in range(2):
                    writer.writerow({
                        "image_path": f"{label}/g{group}/f{frame}.jpg",
                        "label": label,
                        "group_id": f"{label}_plant_{group}",
                    })


def test_group_split_keeps_source_groups_disjoint_and_classes_present(tmp_path):
    source = tmp_path / "annotations.csv"
    _annotations(source)
    output = tmp_path / "splits"
    card = create_group_splits(source, output, seed=9)

    groups = [set(card["group_ids"][name]) for name in ("train", "validation", "test")]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    for split in ("train", "validation", "test"):
        assert set(card["class_counts"][split]) == {"healthy", "blight"}
        assert (output / f"{split}.csv").is_file()


def test_group_split_requires_explicit_group_metadata(tmp_path):
    source = tmp_path / "bad.csv"
    source.write_text("image_path,label\na.jpg,healthy\n", encoding="utf-8")
    with pytest.raises(ValueError, match="group_id"):
        create_group_splits(source, tmp_path / "out")
