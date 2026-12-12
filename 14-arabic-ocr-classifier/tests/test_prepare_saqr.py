import csv
import sys
from pathlib import Path

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_saqr import prepare_dataset


def _dataset():
    result = {}
    for split, writers in {
        "train": ["writer-a", "writer-b"],
        "validation": ["writer-c"],
        "test": ["writer-d"],
    }.items():
        result[split] = {
            "column_names": ["hw_image", "text", "student_id", "category"],
            "rows": [
                {
                    "hw_image": Image.new("RGB", (32, 16), (255, 255, 255)),
                    "text": "مرحبا بالعالم",
                    "student_id": writer,
                    "category": 0,
                }
                for writer in writers
            ],
        }
    return result


class FakeSplit:
    def __init__(self, payload):
        self.column_names = payload["column_names"]
        self.rows = payload["rows"]

    def __iter__(self):
        return iter(self.rows)


def test_prepare_saqr_preserves_writer_splits_and_omits_demographics(tmp_path):
    dataset = {name: FakeSplit(payload) for name, payload in _dataset().items()}
    card = prepare_dataset(dataset, tmp_path / "saqr")

    assert card["writer_independent"] is True
    assert card["split_counts"] == {"train": 2, "validation": 1, "test": 1}
    assert card["writer_overlap_counts"] == {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    }
    train_rows = list(csv.DictReader(
        (tmp_path / "saqr/train.csv").open(encoding="utf-8")
    ))
    assert set(train_rows[0]) == {"image_path", "text"}
    assert "writer-a" not in str(card)
    assert "0boys" not in str(card)
    assert (tmp_path / "saqr/val.csv").is_file()
    assert (tmp_path / "saqr/images/train_00000.png").is_file()


def test_prepare_saqr_rejects_writer_leakage(tmp_path):
    dataset = {name: FakeSplit(payload) for name, payload in _dataset().items()}
    dataset["test"] = FakeSplit({
        "column_names": ["hw_image", "text", "student_id"],
        "rows": [{
            "hw_image": Image.new("RGB", (32, 16)),
            "text": "مرحبا",
            "student_id": "writer-a",
        }],
    })
    with pytest.raises(ValueError, match="Writer leakage"):
        prepare_dataset(dataset, tmp_path / "bad_saqr")


def test_prepare_saqr_rejects_missing_transcription(tmp_path):
    dataset = {name: FakeSplit(payload) for name, payload in _dataset().items()}
    dataset["train"] = FakeSplit({
        "column_names": ["hw_image", "text", "student_id"],
        "rows": [{
            "hw_image": Image.new("RGB", (32, 16)),
            "text": " ",
            "student_id": "writer-a",
        }],
    })
    with pytest.raises(ValueError, match="Missing transcription"):
        prepare_dataset(dataset, tmp_path / "bad_saqr")
