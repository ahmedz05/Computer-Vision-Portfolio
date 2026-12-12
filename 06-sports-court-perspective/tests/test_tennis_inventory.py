import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspect_tennis_dataset import summarize_names


def test_summarize_tennis_archive_members():
    report = summarize_names([
        "dataset/train/images/0001.jpg",
        "dataset/train/labels/0001.json",
        "dataset/val/images/0002.jpg",
        "dataset/README.txt",
    ])
    assert report["file_count"] == 4
    assert report["extension_counts"][".jpg"] == 2
    assert report["extension_counts"][".json"] == 1
    assert report["top_level_counts"] == {"dataset": 4}
    assert "dataset/README.txt" in report["text_files"]
