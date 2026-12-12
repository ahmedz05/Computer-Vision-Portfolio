from pathlib import Path

import pytest
from PIL import Image

from prepare_dataset import create_splits


def _make_video(root: Path, label: str, video_id: str, frames: int = 2):
    folder = root / label / video_id
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(frames):
        Image.new("RGB", (24, 24), color=(index * 20, 80, 120)).save(
            folder / f"frame_{index:04d}.jpg"
        )


def _dataset(root: Path):
    for label in ("real", "fake"):
        for index in range(6):
            _make_video(root, label, f"video_{index:02d}", frames=3)


def test_split_assigns_complete_videos_to_exactly_one_split(tmp_path):
    dataset = tmp_path / "dataset"
    _dataset(dataset)
    output = tmp_path / "manifests"

    counts = create_splits(dataset, output, seed=17)

    assert set(counts["video_counts"]) == {"train", "val", "test"}
    assert all(value > 0 for value in counts["video_counts"].values())

    source_splits = {}
    for split in ("train", "val", "test"):
        with (output / f"{split}.csv").open(encoding="utf-8") as handle:
            import csv
            rows = list(csv.DictReader(handle))
        assert rows
        assert {row["label"] for row in rows} == {"real", "fake"}
        for row in rows:
            source = row["source_video_id"]
            assert source not in source_splits or source_splits[source] == split
            source_splits[source] = split

    assert len(source_splits) == 6


def test_split_rejects_flat_frame_folder_to_prevent_leakage(tmp_path):
    dataset = tmp_path / "dataset"
    class_dir = dataset / "real"
    class_dir.mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(class_dir / "video_001_0001.jpg")
    with pytest.raises(ValueError, match="frame-level splitting is unsafe"):
        create_splits(dataset, tmp_path / "out")


def test_split_requires_three_source_videos_per_class(tmp_path):
    dataset = tmp_path / "dataset"
    for label in ("real", "fake"):
        _make_video(dataset, label, "only_video")
    with pytest.raises(ValueError, match="at least 3 source-video folders"):
        create_splits(dataset, tmp_path / "out")
