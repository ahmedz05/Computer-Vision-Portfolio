import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.evaluate_pklot import build_empty_reference, evaluate_records


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)


def _record(name: str, split: str, occupied: int) -> dict:
    return {
        "image": name,
        "lot_id": "UFPR04",
        "split": split,
        "spaces": [{
            "id": "1",
            "occupied": occupied,
            "polygon": [[10, 10], [50, 10], [50, 50], [10, 50]],
        }],
    }


def test_build_empty_reference_uses_vacant_training_crop_only(tmp_path):
    empty = np.full((64, 64, 3), 100, dtype=np.uint8)
    occupied = empty.copy()
    cv2.rectangle(occupied, (15, 15), (45, 45), (240, 240, 240), -1)
    _write_image(tmp_path / "empty.jpg", empty)
    _write_image(tmp_path / "occupied.jpg", occupied)

    reference = build_empty_reference(
        [_record("occupied.jpg", "train", 1), _record("empty.jpg", "train", 0)],
        tmp_path,
    )
    assert np.array_equal(reference[20, 20], empty[20, 20])


def test_build_empty_reference_reports_spaces_without_vacant_training_sample(tmp_path):
    image = np.full((64, 64, 3), 100, dtype=np.uint8)
    _write_image(tmp_path / "occupied.jpg", image)
    reference, selected = build_empty_reference(
        [_record("occupied.jpg", "train", 1)], tmp_path, return_selected=True
    )
    assert reference.shape == image.shape
    assert selected == set()


def test_evaluate_records_reports_binary_metrics(tmp_path):
    empty = np.full((64, 64, 3), 100, dtype=np.uint8)
    occupied = empty.copy()
    cv2.rectangle(occupied, (15, 15), (45, 45), (240, 240, 240), -1)
    _write_image(tmp_path / "train_empty.jpg", empty)
    _write_image(tmp_path / "test_empty.jpg", empty)
    _write_image(tmp_path / "test_occupied.jpg", occupied)

    records = [
        _record("train_empty.jpg", "train", 0),
        _record("test_empty.jpg", "test", 0),
        _record("test_occupied.jpg", "test", 1),
    ]
    report = evaluate_records(records, tmp_path, pixel_threshold=25,
                              occupancy_threshold=0.12)

    assert report["overall"]["samples"] == 2
    assert report["overall"]["confusion_matrix"] == [[1, 0], [0, 1]]
    assert report["overall"]["accuracy"] == 1.0
    assert report["by_parking_lot"]["UFPR04"]["f1_occupied"] == 1.0
